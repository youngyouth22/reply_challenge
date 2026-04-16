"""
classifier.py
─────────────
Updated Python script for Fraud Detection using LightGBM.
Handles pseudo-labeling for Level 1 based on LLM suspicion scores and amount anomalies.
"""

import sys
import json
import warnings
import numpy as np
import os, platform

# Fix Apple Silicon M1/M2/M3
if platform.system() == 'Darwin' and platform.machine() == 'arm64':
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
    for libomp in [
        '/opt/homebrew/opt/libomp/lib',
        '/usr/local/opt/libomp/lib',
    ]:
        if os.path.exists(libomp):
            os.environ['DYLD_LIBRARY_PATH'] = libomp
            break

warnings.filterwarnings('ignore')

try:
    import lightgbm as lgb
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import f1_score
except ImportError as e:
    print(json.dumps({"error": f"Missing dependency: {e}. Run: pip install lightgbm scikit-learn numpy"}))
    sys.exit(1)

# ─── Feature columns (matched with engineerFeatures.ts) ────────────────────

FEATURE_COLS = [
    'amount', 'amount_log', 'amount_ratio_mean', 'balance_ratio',
    'hour_sin', 'hour_cos', 'is_weekend', 'is_night',
    'type_transfer', 'type_payment', 'type_ecommerce', 'type_debit', 'type_withdrawal',
    'method_card', 'method_iban', 'method_mobile',
    'time_since_last', 'tx_freq_24h', 'tx_freq_7d', 'amount_std_7d',
    'dist_from_home', 'is_foreign_city', 'velocity_kmh',
    'has_related_sms', 'has_related_mail',
    'llm_suspicion', 'llm_phishing', 'llm_soc_eng',
    'n_unique_recipients', 'is_new_recipient',
    'new_recipient_rate_7d', 'new_recipient_rate_change',
]

def to_matrix(feature_list):
    return np.array([
        [float(row.get(col, 0) or 0) for col in FEATURE_COLS]
        for row in feature_list
    ], dtype=np.float32)

def optimize_threshold(probas, labels):
    best_t  = 0.5
    best_f1 = 0.0
    for t_int in range(5, 96):
        t    = t_int / 100
        pred = (probas >= t).astype(int)
        f1   = f1_score(labels, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t  = t
    return best_t, best_f1

def find_best_pseudo_threshold(features):
    """
    Pseudo-labeling for fraud detection level 1.
    Criteria:
    - llm_phishing == 1 OR llm_soc_eng == 1 OR (llm_suspicion > 0.8 AND amount_ratio_mean > 2)
    """
    labels = []
    for r in features:
        llm_phish = r.get('llm_phishing', 0) == 1
        llm_soc   = r.get('llm_soc_eng', 0) == 1
        llm_sus   = r.get('llm_suspicion', 0) >= 0.8
        amt_anom  = r.get('amount_ratio_mean', 1) >= 2.0
        
        is_fraud = 1 if (llm_phish or llm_soc or (llm_sus and amt_anom)) else 0
        labels.append(is_fraud)
    
    ratio = sum(labels) / max(len(labels), 1)
    print(f"[PseudoLabel] Generated {sum(labels)} positives ({ratio:.1%})", file=sys.stderr)
    return labels

def train_and_predict(train_features, train_labels, eval_features):
    X_train = to_matrix(train_features)
    y_train = np.array(train_labels, dtype=np.int32)
    X_eval  = to_matrix(eval_features)

    # Level 1 Override: Pseudo-labeling if no real labels
    if np.sum(y_train) == 0:
        print("[Classifier] No real labels, applying pseudo-labeling", file=sys.stderr)
        y_train = np.array(find_best_pseudo_threshold(train_features), dtype=np.int32)

    # Model Params
    params = {
        'n_estimators': 300,
        'learning_rate': 0.03,
        'num_leaves': 31,
        'max_depth': 6,
        'class_weight': 'balanced',
        'random_state': 42,
        'verbose': -1,
        'reg_alpha': 0.1,
        'reg_lambda': 0.1,
    }

    # CV
    cv_scores = []
    tscv = TimeSeriesSplit(n_splits=3)
    val_probas = np.zeros(len(y_train))
    val_labels = np.zeros(len(y_train))
    mask = np.zeros(len(y_train), dtype=bool)

    for train_idx, val_idx in tscv.split(X_train):
        if np.unique(y_train[train_idx]).size < 2: continue
        m = lgb.LGBMClassifier(**params)
        m.fit(X_train[train_idx], y_train[train_idx])
        p = m.predict_proba(X_train[val_idx])[:, 1]
        val_probas[val_idx] = p
        val_labels[val_idx] = y_train[val_idx]
        mask[val_idx] = True
        cv_scores.append(f1_score(y_train[val_idx], (p >= 0.5).astype(int), zero_division=0))

    cv_f1_mean = float(np.mean(cv_scores)) if cv_scores else 0.0
    
    # Threshold Opt
    if np.any(mask) and np.sum(val_labels[mask]) > 0:
        opt_threshold, _ = optimize_threshold(val_probas[mask], val_labels[mask])
    else:
        opt_threshold = 0.5

    # Final Fit
    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train)
    probas = model.predict_proba(X_eval)[:, 1]

    # Heuristic boost for LLM detected fraud
    sus_idx = FEATURE_COLS.index('llm_suspicion')
    phish_idx = FEATURE_COLS.index('llm_phishing')
    probas = np.where(X_eval[:, sus_idx] >= 0.9, np.maximum(probas, 0.95), probas)
    probas = np.where(X_eval[:, phish_idx] == 1, np.maximum(probas, 0.99), probas)

    return {
        "probas":        probas.tolist(),
        "cv_f1_mean":    cv_f1_mean,
        "threshold_opt": float(opt_threshold),
    }

if __name__ == '__main__':
    try:
        input_data = sys.stdin.read()
        if not input_data:
            print(json.dumps({"error": "No input received"}))
            sys.exit(1)
        payload = json.loads(input_data)
        result  = train_and_predict(
            payload['train_features'],
            payload['train_labels'],
            payload['eval_features'],
        )
        print(json.dumps(result))
    except Exception as e:
        print(json.dumps({"error": str(e)}))
        sys.exit(1)
