"""
Export a self-contained, mathematically exact JSON model bundle for Vigil AI's
static browser inference engine (GitHub Pages compatible).

Exports:
  - RobustScaler parameters (center, scale)
  - IsolationForest trees (flat node arrays + c(max_samples))
  - PCA Autoencoder (mean, 8 principal components, calibration bounds)
  - GradientBoostingClassifier trees (flat node arrays + init prior + learning_rate)
  - Calibrated ensemble weights (0.4 IF + 0.2 AE + 0.4 GBDT) & Precision-Recall curve
  - Reference dataset empirical quantiles & histograms from models/reference_data.csv
"""

import json
import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

FEATURE_COLS = [
    "amount", "amount_ratio_10txn", "amount_zscore_10txn",
    "amount_vs_30txn_mean", "amount_max_10txn_ratio",
    "velocity_1h", "velocity_24h", "velocity_ratio_1h_24h",
    "new_device_flag", "card_present", "cross_border_flag",
    "geo_anomaly_score", "hour_probability", "is_weekend", "is_night",
    "merchant_risk_score", "rule_based_score", "hour_of_day", "day_of_week",
    "user_txn_count_1h",
]

MONITOR_FEATURES = [
    "amount", "amount_ratio_10txn", "velocity_1h", "velocity_24h",
    "geo_anomaly_score", "merchant_risk_score", "rule_based_score",
    "amount_zscore_10txn", "new_device_flag", "cross_border_flag",
]


def generate_training_data(n: int = 80000, fraud_rate: float = 0.025) -> pd.DataFrame:
    """Matches trainer.py data distribution + realistic VIP/stealth overlap."""
    rng = np.random.default_rng(42)
    n_fraud = int(n * fraud_rate)
    n_legit = n - n_fraud

    def make_legit(count: int) -> pd.DataFrame:
        df_l = pd.DataFrame({
            "amount": np.abs(rng.normal(80, 50, count)),
            "amount_ratio_10txn": np.abs(rng.normal(1.0, 0.4, count)),
            "amount_zscore_10txn": rng.normal(0, 1, count),
            "amount_vs_30txn_mean": np.abs(rng.normal(1.0, 0.3, count)),
            "amount_max_10txn_ratio": np.abs(rng.normal(0.7, 0.2, count)),
            "velocity_1h": rng.poisson(1.2, count),
            "velocity_24h": rng.poisson(8, count),
            "velocity_ratio_1h_24h": np.abs(rng.normal(3.6, 1, count)),
            "new_device_flag": rng.binomial(1, 0.05, count),
            "card_present": rng.binomial(1, 0.6, count),
            "cross_border_flag": rng.binomial(1, 0.05, count),
            "geo_anomaly_score": rng.beta(1, 20, count),
            "hour_probability": rng.beta(5, 20, count),
            "is_weekend": rng.binomial(1, 0.28, count),
            "is_night": rng.binomial(1, 0.1, count),
            "merchant_risk_score": rng.beta(1, 30, count),
            "rule_based_score": rng.beta(1, 15, count),
            "hour_of_day": rng.integers(7, 22, count),
            "day_of_week": rng.integers(0, 7, count),
            "user_txn_count_1h": rng.poisson(1, count),
            "is_fraud": 0,
        })
        # Realistic 3% executive travel / legitimate high-spend outliers
        n_vip = int(count * 0.03)
        vip_idx = rng.choice(count, size=n_vip, replace=False)
        df_l.loc[vip_idx, "amount"] *= rng.uniform(4, 16, n_vip)
        df_l.loc[vip_idx, "amount_ratio_10txn"] = df_l.loc[vip_idx, "amount"] / 110.0
        df_l.loc[vip_idx, "amount_zscore_10txn"] = rng.uniform(1.8, 5.5, n_vip)
        df_l.loc[vip_idx, "cross_border_flag"] = rng.binomial(1, 0.7, n_vip)
        df_l.loc[vip_idx, "new_device_flag"] = rng.binomial(1, 0.35, n_vip)
        df_l.loc[vip_idx, "geo_anomaly_score"] = rng.uniform(0.25, 0.85, n_vip)
        df_l.loc[vip_idx, "rule_based_score"] = rng.uniform(0.2, 0.65, n_vip)
        return df_l

    def make_fraud(count: int) -> pd.DataFrame:
        n1 = count // 4
        n2 = count // 4
        n3 = count // 4
        n4 = count - 3 * (count // 4)

        # Card takeover (with subtle cases included)
        ct = make_legit(n1)
        ct["amount"] *= rng.uniform(4, 20, n1)
        ct["amount_ratio_10txn"] = ct["amount"] / 80.0
        ct["amount_zscore_10txn"] = rng.uniform(1.8, 8.0, n1)
        ct["new_device_flag"] = 1
        ct["cross_border_flag"] = 1
        ct["card_present"] = 0
        ct["geo_anomaly_score"] = rng.uniform(0.45, 1.0, n1)
        ct["rule_based_score"] = rng.uniform(0.35, 1.0, n1)

        # Velocity attack
        va = make_legit(n2)
        va["amount"] = rng.uniform(1, 25, n2)
        va["velocity_1h"] = rng.integers(8, 48, n2)
        va["velocity_24h"] = va["velocity_1h"] + rng.integers(4, 25, n2)
        va["new_device_flag"] = rng.binomial(1, 0.85, n2)
        va["card_present"] = 0
        va["user_txn_count_1h"] = va["velocity_1h"]
        va["rule_based_score"] = rng.uniform(0.3, 0.85, n2)

        # ATM cashout (faithful to trainer.py where rule_based_score can stay low)
        atm = make_legit(n3)
        atm["amount"] = rng.choice([200, 400, 500, 1000], n3)
        atm["cross_border_flag"] = 1
        atm["card_present"] = 1
        atm["is_night"] = rng.binomial(1, 0.65, n3)
        atm["geo_anomaly_score"] = rng.uniform(0.5, 1.0, n3)
        atm["rule_based_score"] = rng.uniform(0.15, 0.65, n3)

        # Synthetic identity
        si = make_legit(n4)
        si["amount"] *= rng.uniform(8, 45, n4)
        si["amount_ratio_10txn"] = si["amount"] / 85.0
        si["amount_zscore_10txn"] = rng.uniform(2.2, 10.0, n4)
        si["card_present"] = 0
        si["merchant_risk_score"] = rng.uniform(0.03, 0.35, n4)
        si["rule_based_score"] = rng.uniform(0.35, 0.95, n4)

        fraud_df = pd.concat([ct, va, atm, si], ignore_index=True)
        fraud_df["is_fraud"] = 1
        return fraud_df

    df = pd.concat([make_legit(n_legit), make_fraud(n_fraud)], ignore_index=True)
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def serialize_tree(tree, is_iforest: bool = False) -> dict:
    """Serialize a scikit-learn DecisionTree / ExtraTree into compact flat arrays."""
    t = tree.tree_
    payload = {
        "cl": [int(x) for x in t.children_left],
        "cr": [int(x) for x in t.children_right],
        "f": [int(x) for x in t.feature],
        "t": [round(float(x), 6) for x in t.threshold],
    }
    if is_iforest:
        payload["n"] = [int(x) for x in t.n_node_samples]
    else:
        payload["v"] = [round(float(x[0][0]), 6) for x in t.value]
    return payload


def c_factor(n: int) -> float:
    """Average path length of unsuccessful search in a BST (Isolation Forest)."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return float(2.0 * (np.log(n - 1) + 0.5772156649) - (2.0 * (n - 1) / n))


def eval_gbdt_json(trees: list[dict], init_prior: float, lr: float, X_scaled: np.ndarray) -> np.ndarray:
    """Pure-math GBDT probability matching sklearn's predict_proba(X)[:, 1]."""
    out = np.zeros(len(X_scaled), dtype=float)
    for row_idx, x in enumerate(X_scaled):
        raw = init_prior
        for tree in trees:
            node = 0
            cl, cr, f, thr, vals = tree["cl"], tree["cr"], tree["f"], tree["t"], tree["v"]
            while cl[node] != -1:
                node = cl[node] if x[f[node]] <= thr[node] else cr[node]
            raw += lr * vals[node]
        out[row_idx] = 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))
    return out


def main():
    df = generate_training_data(n=80000, fraud_rate=0.025)
    X = df[FEATURE_COLS].fillna(0).values
    y = df["is_fraud"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train_legit = X_train[y_train == 0]

    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_train_legit_scaled = scaler.transform(X_train_legit)

    # 1. Isolation Forest (40 compact trees, max_samples=256)
    iforest = IsolationForest(
        n_estimators=40,
        max_samples=256,
        contamination=0.025,
        max_features=0.8,
        bootstrap=False,
        random_state=42,
        n_jobs=-1,
    )
    iforest.fit(X_train_legit_scaled)

    # 2. PCA Autoencoder (8 components)
    pca = PCA(n_components=8, random_state=42)
    pca.fit(X_train_legit_scaled)

    # 3. Supervised GBDT classifier
    sample_weights = np.where(y_train == 1, 6.0, 1.0)
    gbdt = GradientBoostingClassifier(
        n_estimators=60,
        max_depth=3,
        learning_rate=0.08,
        subsample=0.8,
        random_state=42,
    )
    gbdt.fit(X_train_scaled, y_train, sample_weight=sample_weights)

    # Evaluate on holdout test set
    if_raw = -iforest.score_samples(X_test_scaled)
    X_rec = pca.inverse_transform(pca.transform(X_test_scaled))
    ae_raw = np.mean((X_test_scaled - X_rec) ** 2, axis=1)
    gbdt_prob = gbdt.predict_proba(X_test_scaled)[:, 1]

    if_min = float(np.percentile(if_raw, 0.5))
    if_max = float(np.percentile(if_raw, 99.5))
    ae_min = float(np.percentile(ae_raw, 0.5))
    ae_max = float(np.percentile(ae_raw, 99.5))

    if_norm = np.clip((if_raw - if_min) / (if_max - if_min + 1e-9), 0.0, 1.0)
    ae_norm = np.clip((ae_raw - ae_min) / (ae_max - ae_min + 1e-9), 0.0, 1.0)
    ensemble = 0.4 * if_norm + 0.2 * ae_norm + 0.4 * gbdt_prob

    roc_auc = float(roc_auc_score(y_test, ensemble))
    avg_prec = float(average_precision_score(y_test, ensemble))

    precision, recall, thresholds = precision_recall_curve(y_test, ensemble)
    valid_thresh = thresholds[recall[:-1] >= 0.90]
    calibrated_threshold = float(valid_thresh[-1]) if len(valid_thresh) > 0 else 0.5

    total_pos = max(int(y_test.sum()), 1)
    total_neg = max(int((y_test == 0).sum()), 1)
    curve_points = []
    for thr in np.linspace(0.05, 0.95, 37):
        preds = ensemble >= thr
        tp = int(np.sum(preds & (y_test == 1)))
        fp = int(np.sum(preds & (y_test == 0)))
        fn = total_pos - tp
        prec_v = tp / max(tp + fp, 1)
        rec_v = tp / total_pos
        fpr_v = fp / total_neg
        curve_points.append({
            "threshold": round(float(thr), 3),
            "precision": round(float(prec_v), 4),
            "recall": round(float(rec_v), 4),
            "fpr": round(float(fpr_v), 5),
            "tp_rate": round(float(tp / len(y_test)), 5),
            "fp_rate_all": round(float(fp / len(y_test)), 5),
            "fn_rate_all": round(float(fn / len(y_test)), 5),
        })

    if_trees = [serialize_tree(est, is_iforest=True) for est in iforest.estimators_]
    if_features = [list(map(int, feats)) for feats in iforest.estimators_features_]
    gbdt_trees = [serialize_tree(est[0], is_iforest=False) for est in gbdt.estimators_]
    p0 = float(np.average(y_train, weights=sample_weights))
    init_prior = float(np.log(p0 / (1.0 - p0)))

    X_chk = X_test_scaled[:50]
    c_norm = c_factor(256)
    if_js = []
    for x in X_chk:
        dsum = 0.0
        for tree, f_map in zip(if_trees, if_features):
            x_sub = x[f_map]
            node, depth = 0, 0
            cl, cr, f, thr, n_arr = tree["cl"], tree["cr"], tree["f"], tree["t"], tree["n"]
            while cl[node] != -1:
                node = cl[node] if x_sub[f[node]] <= thr[node] else cr[node]
                depth += 1
            dsum += depth + c_factor(n_arr[node])
        if_js.append(2.0 ** (-(dsum / len(if_trees)) / c_norm))
    if_js = np.array(if_js)
    if_sk = -iforest.score_samples(X_chk)
    gb_js = eval_gbdt_json(gbdt_trees, init_prior, float(gbdt.learning_rate), X_chk)
    gb_sk = gbdt.predict_proba(X_chk)[:, 1]
    print(f"Max IF diff:   {np.max(np.abs(if_js - if_sk)):.8f}")
    print(f"Max GBDT diff: {np.max(np.abs(gb_js - gb_sk)):.8f}")
    print(f"ROC-AUC: {roc_auc:.4f} | Avg Precision: {avg_prec:.4f} | Threshold(90% rec): {calibrated_threshold:.4f}")

    # Evaluate on real models/reference_data.csv too!
    ref_path = os.path.join("models", "reference_data.csv")
    ref_df = pd.read_csv(ref_path) if os.path.exists(ref_path) else df.sample(5000, random_state=42)
    X_ref = scaler.transform(ref_df[FEATURE_COLS].fillna(0).values)
    if_r = np.clip((-iforest.score_samples(X_ref) - if_min) / (if_max - if_min + 1e-9), 0, 1)
    ae_r = np.clip((np.mean((X_ref - pca.inverse_transform(pca.transform(X_ref))) ** 2, axis=1) - ae_min) / (ae_max - ae_min + 1e-9), 0, 1)
    gb_r = gbdt.predict_proba(X_ref)[:, 1]
    ens_r = 0.4 * if_r + 0.2 * ae_r + 0.4 * gb_r
    print(f"Reference CSV ROC-AUC: {roc_auc_score(ref_df['is_fraud'], ens_r):.4f}")

    feature_stats = {}
    legit_ref = ref_df[ref_df["is_fraud"] == 0]
    fraud_ref = ref_df[ref_df["is_fraud"] == 1]

    for col in FEATURE_COLS:
        vals = ref_df[col].dropna().values
        l_vals = legit_ref[col].dropna().values
        f_vals = fraud_ref[col].dropna().values
        entry = {
            "mean": round(float(np.mean(vals)), 5),
            "std": round(float(np.std(vals)) or 1.0, 5),
            "legit_mean": round(float(np.mean(l_vals)), 5),
            "legit_std": round(float(np.std(l_vals)) or 1.0, 5),
            "fraud_mean": round(float(np.mean(f_vals)), 5) if len(f_vals) else 0.0,
            "min": round(float(np.min(vals)), 5),
            "max": round(float(np.max(vals)), 5),
            "gbdt_importance": round(float(gbdt.feature_importances_[FEATURE_COLS.index(col)]), 5),
        }
        if col in MONITOR_FEATURES:
            q_pts = np.quantile(vals, np.linspace(0, 1, 120))
            unique_vals = np.unique(vals)
            if len(unique_vals) <= 2:
                edges = np.array([-0.5, 0.5, 1.5])
            else:
                q_edges = np.unique(np.quantile(vals, np.linspace(0, 1, 11)))
                edges = q_edges if len(q_edges) >= 5 else np.histogram_bin_edges(vals, bins=10)
            hist_counts, _ = np.histogram(vals, bins=edges)
            hist_pct = np.clip(hist_counts / max(len(vals), 1), 1e-3, 1.0)
            entry["quantiles"] = [round(float(v), 5) for v in q_pts]
            entry["psi_edges"] = [round(float(v), 5) for v in edges]
            entry["psi_expected"] = [round(float(v), 6) for v in hist_pct]
        feature_stats[col] = entry

    bundle = {
        "metadata": {
            "version": "2.1.0-web",
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "n_samples": len(df),
            "reference_samples": len(ref_df),
            "fraud_rate": round(float(y.mean()), 4),
            "roc_auc": round(roc_auc, 4),
            "avg_precision": round(avg_prec, 4),
            "calibrated_threshold": round(calibrated_threshold, 4),
            "weights": {"iforest": 0.4, "autoencoder": 0.2, "gbdt": 0.4},
        },
        "feature_cols": FEATURE_COLS,
        "monitor_features": MONITOR_FEATURES,
        "scaler": {
            "center": [round(float(x), 6) for x in scaler.center_],
            "scale": [round(float(x), 6) for x in scaler.scale_],
        },
        "pca": {
            "mean": [round(float(x), 6) for x in pca.mean_],
            "components": [[round(float(v), 6) for v in row] for row in pca.components_],
            "bounds": {"min": round(ae_min, 6), "max": round(ae_max, 6)},
        },
        "iforest": {
            "max_samples": 256,
            "c_norm": round(c_norm, 6),
            "bounds": {"min": round(if_min, 6), "max": round(if_max, 6)},
            "feature_subsets": if_features,
            "trees": if_trees,
        },
        "gbdt": {
            "init_prior": round(init_prior, 6),
            "learning_rate": round(float(gbdt.learning_rate), 6),
            "trees": gbdt_trees,
        },
        "pr_curve": curve_points,
        "feature_stats": feature_stats,
    }

    os.makedirs("web-ui", exist_ok=True)
    out_path = os.path.join("web-ui", "model_bundle.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, separators=(",", ":"))
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Exported {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
