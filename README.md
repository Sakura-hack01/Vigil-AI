# 🔐 Vigil AI

> Real-time financial anomaly detection platform combining a Kafka/Flink/FastAPI MLOps pipeline with a browser-native ensemble ML observatory, 207-country live threat map, counterfactual forensics, capital threshold calibration, and statistical drift detection.

**Live GitHub Pages Web Observatory:** https://sakura-hack01.github.io/Vigil-AI/

---

## Web Observatory (GitHub Pages + Hybrid FastAPI Bridge)

The static application in [`web-ui/`](./web-ui) runs Vigil AI's real-time detection and MLOps diagnostics **100% client-side** (zero backend required for GitHub Pages), styled in a London Business School–inspired editorial palette (`#001e62` deep navy, `#ebe8e5` warm stone, `#c8103e` crimson, `#dc582a` highlights) with optional live bridging to a local FastAPI `server.py` backend.

### Key Capabilities

- **Every-Country World Map & Live Sweep (`web-ui/world_countries.json`)**:
  - Covers **207 countries and territories** (`206` active commerce nations + microstates such as `SG`, `HK`, `MT`, `BH`, `MC`, etc.) with point-in-polygon hover/click inspection, region zoom (`Europe`, `Asia`, `North America`, `South America`, `Africa`, `Oceania`), searchable all-country risk matrix, and one-click **All-Countries Live Sweep**.
- **Pure-JS Ensemble Inference (`web-ui/engine.js` + `web-ui/model_bundle.json`)**:
  - Executes exported `RobustScaler`, `IsolationForest` (40 trees, 40% weight), `PCA(8)` reconstruction error (20% weight), and `GradientBoostingClassifier` (60 trees, 40% weight) exported by `export_web_model.py` (`ROC-AUC: 0.9995`, 90%-recall threshold `0.672`).
- **Stateful Flink Stream Simulator & Manual Payload Lab**:
  - Simulates per-user sliding windows (`amount_ratio_10txn`, `amount_zscore_10txn`, `velocity_1h`, `velocity_24h`, Haversine `geo_anomaly_score`, `rule_based_score`), 4 attack patterns (`card_takeover`, `velocity_attack`, `atm_cashout`, `synthetic_identity`), VIP travel edge cases, and sinusoidal concept drift.
- **Forensic Causal Attribution & Counterfactual Recourse**:
  - Decomposes every prediction across all 3 models, ranks causal feature deviations vs. the legitimate training cohort, and computes minimal actionable counterfactual changes (`Test Flip`).
- **Threshold Economics & Capital Calibrator**:
  - Interactive validation Precision–Recall and monthly Net Capital Protected curve balancing avoided chargebacks against false-decline customer friction and analyst review costs.
- **Private Batch CSV / JSON Auditor**:
  - 100% in-browser drag-and-drop auditing (`up to 2,000 rows`) with automatic Flink feature enrichment, dataset drift checks against `models/reference_data.csv`, and annotated CSV/JSON export.
- **Statistical Drift Observatory**:
  - Live 2-sample **Kolmogorov–Smirnov** test, **Population Stability Index (PSI)**, **1D Wasserstein distance**, and **CUSUM (`k=0.5, h=5.0`)** change-point monitoring with distribution overlays and drift surge simulation.

---

## Hosting & Local Preview

### GitHub Pages Deployment

1. Push to `main` on `https://github.com/Sakura-hack01/Vigil-AI.git`.
2. Open **Settings → Pages → Build and deployment → Source** in your repository and choose **GitHub Actions**.
3. The workflow at [`.github/workflows/deploy-pages.yml`](./.github/workflows/deploy-pages.yml) automatically deploys `./web-ui` on every push to `main`.

### Local Static Preview

```bash
python -m http.server 8765 --directory web-ui
# Open http://localhost:8765
```

### Regenerating Browser Model & Map Assets

```bash
# Re-train and export browser ML ensemble + PR calibration + reference quantiles
python export_web_model.py

# Rebuild compact 207-country GeoJSON bundle (requires Natural Earth GeoJSON source)
python build_world_map.py
```

---

## Full MLOps Pipeline Architecture

```
LAYER 1: DATA INGESTION                    LAYER 2: FEATURE ENGINEERING
─────────────────────────                  ─────────────────────────────
┌──────────────────────┐ raw-transactions  ┌─────────────────────────────┐
│ Transaction Producer │──────────────────▶│ Flink-Style Processor       │
│ • 200 TPS (Kafka LZ4)│                   │ • Amount ratio / Z-score    │
│ • 4 fraud patterns   │                   │ • Velocity 1h / 24h         │
│ • Concept drift sim  │                   │ • Haversine geo anomaly     │
└──────────────────────┘                   │ • Redis feature cache       │
                                           └──────────────┬──────────────┘
                                                          │ engineered-features
                                                          ▼
LAYER 4: MLOPS / OBSERVABILITY             LAYER 3: INFERENCE
──────────────────────────────             ─────────────────────────────────
┌──────────────────────────┐               ┌──────────────────────────────┐
│ Drift Detector           │               │ Ensemble Model Server        │
│ • KS Test per feature    │◀──────────────│ • Isolation Forest (40%)     │
│ • PSI score tracking     │ fraud-preds   │ • Autoencoder PCA (20%)      │
│ • Wasserstein distance   │               │ • XGBoost / GBDT (40%)       │
│ • CUSUM gradual drift    │               │ • FastAPI REST + gRPC        │
│ • Auto-retrain trigger   │               │ • Hot model reload (RLock)   │
└───────────┬──────────────┘               └──────────────────────────────┘
            │
            ▼
┌──────────────────────────┐               LAYER 5: WEB OBSERVATORY
│ Observability Stack      │               ─────────────────────────────────
│ • Prometheus metrics     │               ┌──────────────────────────────┐
│ • Grafana dashboards     │               │ GitHub Pages / Nginx Web UI  │
│ • Alertmanager rules     │               │ • Browser ML + FastAPI Bridge│
└──────────────────────────┘               └──────────────────────────────┘
```

---

## Quick Start (Full Docker Stack)

```bash
# One command startup
bash start.sh

# Or manual compose
docker-compose up -d
```

| Service | URL |
|---------|-----|
| Web Observatory (Nginx) | http://localhost:8080 |
| Fraud API (Swagger / CORS) | http://localhost:8000/docs |
| Grafana Dashboard | http://localhost:3000 (`admin`/`admin`) |
| Prometheus | http://localhost:9090 |
| Kafka UI | http://localhost:8090 |
| Flink Dashboard | http://localhost:8081 |
| Alertmanager | http://localhost:9093 |

> **Hybrid Mode:** Open the GitHub Pages UI (or `http://localhost:8080`), click **Connect FastAPI Backend**, and enter `http://localhost:8000` to score manual simulator requests against your running `server.py` container.

---

## API Usage (`server.py`)

### Single Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "txn-abc123",
    "user_id": "user_00001",
    "amount": 4500.00,
    "amount_ratio_10txn": 12.5,
    "velocity_1h": 15,
    "new_device_flag": 1,
    "cross_border_flag": 1,
    "geo_anomaly_score": 0.85
  }'
```

### Batch Prediction (up to 1000) & Hot Reload

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '[{"transaction_id": "txn-001", "user_id": "user_00001", "amount": 4500.0}]'

curl -X POST http://localhost:8000/model/reload
```

---

## Kubernetes Deployment

```bash
docker build -t fraud-pipeline/producer:latest -f Dockerfile.producer .
docker build -t fraud-pipeline/feature-job:latest -f Dockerfile.job .
docker build -t fraud-pipeline/fraud-detector:latest -f Dockerfile.server .
docker build -t fraud-pipeline/drift-detector:latest -f Dockerfile.drift .

kubectl apply -f deployment.yaml
kubectl get hpa -n fraud-detection
```

---

## Grafana Alerts

| Alert | Condition | Severity |
|-------|-----------|----------|
| `HighFraudRate` | Rate > 10% for 2m | Critical |
| `LowFraudRate` | Rate < 0.1% for 5m | Warning |
| `HighPredictionLatency` | REST P99 > 50ms | Warning |
| `KafkaLatencyHigh` | Kafka P99 > 10ms | Warning |
| `PredictionRateDrop` | < 1 TPS for 3m | Critical |
| `DataDrift` | Rate +50% vs 30m ago | Warning |

---

## Project Structure

```
Vigil-AI/
├── .github/workflows/
│   └── deploy-pages.yml     # GitHub Actions Pages deployment for ./web-ui
├── web-ui/
│   ├── index.html           # LBS-styled Vigil AI Web Observatory
│   ├── styles.css           # London Business School color & editorial grid tokens
│   ├── engine.js            # Browser ML ensemble, Flink sim, KS/PSI/Wasserstein/CUSUM
│   ├── app.js               # Interactive 207-country map, forensics, economics & batch UI
│   ├── model_bundle.json    # Exported RobustScaler + IF + PCA(8) + GBDT + PR curve
│   ├── world_countries.json # Compact 207-country GeoJSON polygons & centroids
│   ├── Dockerfile           # Nginx static container
│   └── .nojekyll
├── models/
│   ├── fraud_model.pkl      # Pickled Python ensemble model
│   └── reference_data.csv   # 5,000-row stratified drift baseline
├── producer.py              # Kafka stream producer (4 fraud patterns, concept drift)
├── feature_job.py           # Flink-style 20-feature processor & Redis feature store
├── trainer.py               # Isolation Forest + PCA Autoencoder + XGBoost trainer
├── server.py                # FastAPI REST + gRPC + Kafka consumer + Prometheus server
├── drift_detector.py        # KS + PSI + Wasserstein + CUSUM + retraining trigger
├── export_web_model.py      # Exports scikit-learn ensemble & quantiles to web-ui/
├── build_world_map.py       # Compiles Natural Earth polygons into world_countries.json
├── docker-compose.yml       # Full local multi-service orchestration
├── deployment.yaml          # Kubernetes deployment + HPA (2→20 pods)
├── prometheus.yml           # Prometheus scrape config
├── alert_rules.yml          # Alertmanager rules
├── alertmanager.yml         # Slack alert routing
├── dashboard.yml            # Grafana provisioning config
├── fraud_pipeline.json      # Grafana dashboard definition
├── init_db.sql              # Postgres schema
└── start.sh                 # One-command pipeline startup
```
