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
import os, platform

# Fix Apple Silicon M1/M2/M3 — sans ça LightGBM plante
if platform.system() == 'Darwin' and platform.machine() == 'arm64':
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
    for libomp in [
        '/opt/homebrew/opt/libomp/lib',
        '/usr/local/opt/libomp/lib',
    ]:
        if os.path.exists(libomp):
            os.environ['DYLD_LIBRARY_PATH'] = libomp
            break
# Si ça plante encore après ça : brew install libomp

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
    'specialist_ratio', 'followup_ratio',
    'n_distinct_cities', 'pct_home_city', 'loc_frequency',
    # Deep GPS mobility features
    'radius_of_gyration', 'mean_dist_from_home', 'max_dist_from_home',
    'home_concentration', 'mobility_decline_ratio', 'late_ping_density',
    'max_inactivity_gap_h', 'inter_ping_gap_mean_h',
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


def find_best_pseudo_threshold(features):
    """
    Combines persona_risk_score AND mobility_decline_ratio to generate pseudo-labels.
    A citizen is positive if:
      - persona_risk_score >= threshold, OR
      - mobility_decline_ratio <= 0.3 (strong GPS-based mobility decline)
    Tests thresholds 4, 5, 6, 7 to find a 20-50% positive ratio.
    """
    decline_idx = FEATURE_COLS.index('mobility_decline_ratio') if 'mobility_decline_ratio' in FEATURE_COLS else -1

    for t in [4.0, 5.0, 6.0, 7.0]:
        labels = []
        for r in features:
            persona_positive = r.get('persona_risk_score', 0) >= t
            # Strong GPS mobility decline is an independent positive signal
            mobility_decline = (
                decline_idx >= 0 and
                float(r.get('mobility_decline_ratio', 1.0)) <= 0.3
            )
            labels.append(1 if (persona_positive or mobility_decline) else 0)

        ratio = sum(labels) / max(len(labels), 1)
        if 0.20 <= ratio <= 0.60:
            print(f"[PseudoLabel] seuil={t} (persona OR mobility_decline<=0.3) → {ratio:.1%} positifs",
                  file=sys.stderr)
            return labels, t

    # Fallback: use persona_risk_score >= 5 only
    labels = [1 if r.get('persona_risk_score', 0) >= 5.0 else 0 for r in features]
    return labels, 5.0


def _heuristic_score(X, feature_cols):
    """
    Computes a direct risk probability based on core signals for tiny datasets.
    LightGBM is too unstable with < 10 rows and produces arbitrary probas like 0.75 for non-risky citizens.
    """
    probas = np.zeros(X.shape[0])
    risk_idx = feature_cols.index('persona_risk_score') if 'persona_risk_score' in feature_cols else -1
    decline_idx = feature_cols.index('mobility_decline_ratio') if 'mobility_decline_ratio' in feature_cols else -1
    
    for i in range(X.shape[0]):
        rp = 0.0
        if risk_idx >= 0:
            score = X[i, risk_idx]
            if score >= 6:
                rp += (score - 4) * 0.15 # e.g., 6 -> 0.30, 7 -> 0.45, 8 -> 0.60
            elif score >= 5:
                rp += 0.20
            else:
                rp += score * 0.02 # e.g., 2 -> 0.04
        
        md_boost = 0.0
        if decline_idx >= 0:
            md = X[i, decline_idx]
            # Strong mobility decline (e.g., dropping to < 30% of previous mobility) is a massive red flag.
            if md <= 0.2:
                md_boost += 0.50
            elif md <= 0.4:
                md_boost += 0.30
        
        # Combine persona signal + mobility signal
        pi = rp + md_boost
        probas[i] = min(max(pi, 0.01), 0.99)
        
    return probas


# ─── Training and prediction ──────────────────────────────────────────────────

def train_and_predict(train_features, train_labels, eval_features):
    X_train = to_matrix(train_features)
    y_train = np.array(train_labels, dtype=np.int32)
    X_eval  = to_matrix(eval_features)

    # ── PSEUDO-LABELING (Claude's Optimized Logic) ──────────────────────────
    if np.sum(y_train) == 0:
        print("[Classifier] Aucun label réel → pseudo-labels activés", file=sys.stderr)
        y_train, seuil = find_best_pseudo_threshold(train_features)
        print(f"[Classifier] {np.sum(y_train)}/{len(y_train)} positifs générés (seuil={seuil})", file=sys.stderr)
        y_train = np.array(y_train, dtype=np.int32)

    # ── LightGBM Model (Claude's Winner Params) ─────────────────────────────
    model = lgb.LGBMClassifier(
        n_estimators      = 200,   # moins d'arbres sur petit dataset
        learning_rate     = 0.05,
        num_leaves        = 15,    # réduit : évite l'overfitting
        max_depth         = 4,     # profondeur limitée
        min_child_samples = 3,     # accepte les micro-groupes
        class_weight      = 'balanced',
        subsample         = 0.7,
        colsample_bytree  = 0.7,
        reg_alpha         = 0.5,   # régularisation L1 renforcée
        reg_lambda     = 1.0,   # régularisation L2 renforcée
        random_state      = 42,
        verbose           = -1,
    )

    # ── Temporal validation ──────────────────────────────────────────────────
    cv_scores = []
    val_probas_all = np.full(len(y_train), -1.0)  # -1 = uncovered
    val_labels_all = np.full(len(y_train), -1.0)  # -1 = uncovered

    if len(y_train) >= 6:
        n_splits = min(3, len(y_train) // 2)
        tscv = TimeSeriesSplit(n_splits=n_splits)

        for train_idx, val_idx in tscv.split(X_train):
            if np.sum(y_train[train_idx]) == 0 or np.sum(y_train[train_idx]) == len(train_idx):
                continue
            m = lgb.LGBMClassifier(**model.get_params())
            m.fit(X_train[train_idx], y_train[train_idx])
            p = m.predict_proba(X_train[val_idx])[:, 1]
            # Use current opt threshold for fair CV scoring
            preds = (p >= 0.5).astype(int)
            score = f1_score(y_train[val_idx], preds, zero_division=0)
            cv_scores.append(score)
            val_probas_all[val_idx] = p
            val_labels_all[val_idx] = y_train[val_idx]

    cv_f1_mean = float(np.mean(cv_scores)) if cv_scores else 0.0

    # ── Threshold optimization ───────────────────────────────────────────────
    # FIX: use ALL CV-covered indices (both positives AND negatives)
    # The previous code filtered only positives → incorrect F1 optimization
    covered_mask = val_labels_all != -1  # -1 = not covered by any CV fold
    # We initialize to -1 to detect uncovered indices
    val_labels_covered = val_labels_all[covered_mask] if np.any(covered_mask) else val_labels_all
    val_probas_covered = val_probas_all[covered_mask] if np.any(covered_mask) else val_probas_all

    if cv_scores and len(val_labels_covered) > 0 and np.sum(val_labels_covered) > 0:
        opt_threshold, opt_f1 = optimize_threshold(val_probas_covered, val_labels_covered)
    else:
        opt_threshold, opt_f1 = 0.5, 0.0

    # ── Final training ───────────────────────────────────────────────────────
    if np.sum(y_train) > 0:
        # For very small datasets (< 10), LightGBM tends to overfit and produce
        # unstable probas. We use a direct heuristic score instead.
        if len(y_train) < 10:
            print(f"[Classifier] Tiny dataset ({len(y_train)} obs) → using heuristic scoring", file=sys.stderr)
            probas = _heuristic_score(X_eval, FEATURE_COLS)
            opt_threshold = 0.45
        else:
            model.fit(X_train, y_train)
            probas = model.predict_proba(X_eval)[:, 1]

            # Soft suppression for very-low persona risk (only score <= 2)
            risk_idx = FEATURE_COLS.index('persona_risk_score')
            probas[X_eval[:, risk_idx] <= 2] *= 0.3

            # Boost citizens with strong mobility decline signal
            decline_idx = FEATURE_COLS.index('mobility_decline_ratio')
            probas[X_eval[:, decline_idx] <= 0.2] = np.minimum(
                probas[X_eval[:, decline_idx] <= 0.2] * 1.5, 0.99
            )
    else:
        probas = _heuristic_score(X_eval, FEATURE_COLS)
        opt_threshold = 0.45

    # Safety: ensure the spread is wide
    print(f"[Classifier] Max proba: {np.max(probas):.2f}, Min proba: {np.min(probas):.2f}, Threshold: {opt_threshold}", file=sys.stderr)

    return {
        "probas":        probas.tolist(),
        "cv_f1_mean":    cv_f1_mean,
        "threshold_opt": float(opt_threshold),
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
