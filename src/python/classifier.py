"""
classifier.py
─────────────
Python script called by the Mastra classifierTool via exec/child_process.

Protocol:
  - Input  : JSON on stdin { train_features, train_labels, eval_features }
  - Output : JSON on stdout { probas: [...], cv_f1_mean: float, threshold_opt: float }
  - Errors : stderr (logs only, does not affect output JSON)

Prerequisites:
  pip install lightgbm scikit-learn numpy
"""

import sys
import json
import warnings
import numpy as np

warnings.filterwarnings('ignore')

try:
    import lightgbm as lgb
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.metrics import f1_score
except ImportError as e:
    print(json.dumps({"error": f"Missing dependency: {e}. Run: pip install lightgbm scikit-learn numpy"}))
    sys.exit(1)


# ─── Feature columns (in the same order as engineerFeatures.ts) ─────────────

FEATURE_COLS = [
    'pai_mean', 'pai_mean_7d', 'pai_min', 'pai_trend',
    'sqi_mean', 'sqi_mean_7d', 'sqi_min', 'sqi_trend',
    'eel_mean', 'eel_max',
    'n_events', 'coaching_ratio', 'screening_ratio',
    'n_distinct_cities', 'pct_home_city', 'loc_frequency',
    'age', 'job_risk_encoded',
    'persona_risk_score', 'persona_withdrawal',
    'persona_sleep_issues', 'persona_mob_declining',
    'persona_routine_broken',
]


# ─── Dictionary → numpy array conversion ──────────────────────────────────────

def to_matrix(feature_list):
    return np.array([
        [float(row.get(col, 0) or 0) for col in FEATURE_COLS]
        for row in feature_list
    ], dtype=np.float32)


# ─── Optimisation du seuil F1 ─────────────────────────────────────────────────

def optimize_threshold(probas, labels):
    """
    Scans thresholds from 0.05 to 0.95 and returns the one that maximizes F1.
    This is the key technique that gives us 5-15 points over threshold=0.5.
    """
    best_t  = 0.5
    best_f1 = 0.0

    for t_int in range(5, 96):   # 0.05 → 0.95
        t    = t_int / 100
        pred = (probas >= t).astype(int)
        f1   = f1_score(labels, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t  = t

    return best_t, best_f1


# ─── Training and prediction ──────────────────────────────────────────────────

def train_and_predict(train_features, train_labels, eval_features):
    X_train = to_matrix(train_features)
    y_train = np.array(train_labels, dtype=np.int32)
    X_eval  = to_matrix(eval_features)

    # ── LightGBM Model ───────────────────────────────────────────────────────
    model = lgb.LGBMClassifier(
        n_estimators   = 400,
        learning_rate  = 0.04,
        num_leaves     = 31,
        max_depth      = 6,
        min_child_samples = 10,
        class_weight   = 'balanced',   # CRITICAL: compensates for 0/1 imbalance
        subsample      = 0.8,
        colsample_bytree = 0.8,
        reg_alpha      = 0.1,
        reg_lambda     = 0.1,
        random_state   = 42,
        verbose        = -1,
    )

    # ── Temporal validation (NEVER use random split) ─────────────────────────
    cv_scores = []
    val_probas_all = np.zeros(len(y_train))
    val_labels_all = np.zeros(len(y_train))

    if len(y_train) >= 10:
        n_splits = min(5, len(y_train) // 2)
        tscv = TimeSeriesSplit(n_splits=n_splits)

        for train_idx, val_idx in tscv.split(X_train):
            m = lgb.LGBMClassifier(**model.get_params())
            m.fit(X_train[train_idx], y_train[train_idx])
            p = m.predict_proba(X_train[val_idx])[:, 1]
            preds = (p >= 0.5).astype(int)
            score = f1_score(y_train[val_idx], preds, zero_division=0)
            cv_scores.append(score)
            val_probas_all[val_idx] = p
            val_labels_all[val_idx] = y_train[val_idx]

    cv_f1_mean = float(np.mean(cv_scores)) if cv_scores else 0.0
    print(f"[Classifier] CV F1 (TimeSeriesSplit): {cv_f1_mean:.4f}", file=sys.stderr)

    # ── Threshold optimization on validation ─────────────────────────────────
    val_mask = val_labels_all.astype(bool) | True   # use all CV predictions
    if cv_scores:
        opt_threshold, opt_f1 = optimize_threshold(val_probas_all, val_labels_all)
    else:
        opt_threshold, opt_f1 = 0.5, 0.0

    print(f"[Classifier] Optimal threshold found: {opt_threshold:.2f} (F1={opt_f1:.4f})", file=sys.stderr)

    # ── Final training on ALL data ───────────────────────────────────────────
    model.fit(X_train, y_train)

    # ── Probability Calibration (Platt scaling) ──────────────────────────────
    # Calibrate on the most recent 20% (most representative of the future)
    cal_size  = max(5, len(X_train) // 5)
    X_cal     = X_train[-cal_size:]
    y_cal     = y_train[-cal_size:]

    try:
        calibrated = CalibratedClassifierCV(model, cv='prefit', method='sigmoid')
        calibrated.fit(X_cal, y_cal)
        probas = calibrated.predict_proba(X_eval)[:, 1]
    except Exception as e:
        print(f"[Classifier] Calibration failed, using raw: {e}", file=sys.stderr)
        probas = model.predict_proba(X_eval)[:, 1]

    # ── Feature importance (top 5 for log) ────────────────────────────────────
    importances = model.feature_importances_
    top_idx = np.argsort(importances)[::-1][:5]
    for i in top_idx:
        if importances[i] > 0:
            print(f"[Classifier] Feature #{i} '{FEATURE_COLS[i]}' importance={importances[i]}", file=sys.stderr)

    return {
        "probas":        probas.tolist(),
        "cv_f1_mean":    cv_f1_mean,
        "threshold_opt": opt_threshold,
    }


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    try:
        payload = json.loads(sys.stdin.read())
        result  = train_and_predict(
            payload['train_features'],
            payload['train_labels'],
            payload['eval_features'],
        )
        print(json.dumps(result))
    except Exception as e:
        print(json.dumps({"error": str(e), "probas": [], "cv_f1_mean": 0, "threshold_opt": 0.5}))
        sys.exit(1)
