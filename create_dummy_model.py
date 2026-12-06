"""
Generate a dummy fraud detection model for development/demo purposes.
Creates a pickle file with the same structure the server expects.
"""
import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from xgboost import XGBClassifier
from datetime import datetime
import os

FEATURE_COLS = [
    "amount", "amount_ratio_10txn", "amount_zscore_10txn",
    "amount_vs_30txn_mean", "amount_max_10txn_ratio",
    "velocity_1h", "velocity_24h", "velocity_ratio_1h_24h",
    "new_device_flag", "card_present", "cross_border_flag",
    "geo_anomaly_score", "hour_probability", "is_weekend", "is_night",
    "merchant_risk_score", "rule_based_score", "hour_of_day", "day_of_week",
    "user_txn_count_1h",
]

n_features = len(FEATURE_COLS)
n_samples = 500

np.random.seed(42)

# Generate synthetic training data
X = np.random.randn(n_samples, n_features)
y = (np.random.rand(n_samples) > 0.95).astype(int)  # ~5% fraud

# Train components
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

iforest = IsolationForest(n_estimators=50, contamination=0.05, random_state=42)
iforest.fit(X_scaled)

pca = PCA(n_components=min(10, n_features))
pca.fit(X_scaled)

xgb = XGBClassifier(n_estimators=50, max_depth=3, random_state=42, use_label_encoder=False, eval_metric='logloss')
xgb.fit(X_scaled, y)

# Package as the server expects
artifacts = {
    "scaler": scaler,
    "iforest": iforest,
    "autoencoder": {"pca": pca},
    "xgboost": xgb,
    "threshold": 0.5,
    "metadata": {
        "version": "1.0.0-demo",
        "trained_at": datetime.utcnow().isoformat(),
        "features": FEATURE_COLS,
    }
}

os.makedirs("models", exist_ok=True)
model_path = os.path.join("models", "fraud_model.pkl")
with open(model_path, "wb") as f:
    pickle.dump(artifacts, f)

print(f"Dummy model saved to {model_path}")
print(f"  Version: {artifacts['metadata']['version']}")
print(f"  Features: {n_features}")
print(f"  Samples trained on: {n_samples}")
