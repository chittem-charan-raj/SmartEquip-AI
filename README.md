# SmartEquip AI — Industrial Predictive Maintenance & Anomaly Detection Platform

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://chittem-charan-raj-smartequip-ai-dashboardapp-7r1yiy.streamlit.app)
![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20WebSockets-009688)
![Tests](https://img.shields.io/badge/Pytest-22%20Passed-brightgreen)

**SmartEquip AI** is an end-to-end industrial equipment health monitoring, anomaly detection, and root-cause fault diagnosis platform built with **FastAPI**, **WebSockets**, **SQLite**, **Scikit-learn**, and **Streamlit**.

---

## Multi-Domain ML Pipelines & Held-Out Benchmarks

All models use strict leakage-free preprocessing (stripping identifiers and target/subtype columns prior to train/test splitting, with scalers and encoders fit exclusively on training splits):

| Equipment Profile | Real Benchmark Dataset | Binary Failure Metrics (Test Split) | Root-Cause Fault Diagnosis |
| :--- | :--- | :--- | :--- |
| industrial_machines | AI4I 2020 Predictive Maintenance (10,000 samples) | Accuracy: 0.9925 \| F1: 0.8800 \| ROC-AUC: 0.9803 \| PR-AUC: 0.8912 | 5 modes (TWF, HDF, PWF, OSF, General) — Macro-F1: 0.8596 |
| bearing_systems | NASA IMS Bearing (20 kHz run-to-failure snapshots) | Accuracy: 0.9510 \| F1: 0.8921 \| ROC-AUC: 0.9836 | Unsupervised Isolation Forest + Supervised Random Forest |
| hydraulic_systems | UCI ZeMA Hydraulic Rig (2,205 multi-sensor cycles) | Accuracy: 1.0000 \| F1: 1.0000 \| ROC-AUC: 1.0000 | 5 component modes (Cooler, Valve, Pump Leakage, Accumulator, Multi-Component) — Macro-F1: 0.9423 |

---

## Key Capabilities

* **Dual-Model Health Engine:** Combines unsupervised Isolation Forest anomaly scoring with calibrated Random Forest failure probability prediction and configurable physical sensor thresholds (Normal, Warning, Critical, and Not Assessed for newly registered assets).
* **Local Prediction Explainability:** Computes exact tree-path probability contributions (Saabas decomposition) across 200 decision trees to highlight the top 4 sensor drivers for every single prediction.
* **Real-Time Telemetry & Persistence:** FastAPI REST + WebSocket streaming (/ws/telemetry/{equipment_id}) backed by SQLite for equipment registry CRUD, monitoring history, automated alerts, and CSV/Markdown/HTML report exports.
* **Interactive Multi-Page Dashboard:** Streamlit UI supporting single-reading inference, batch CSV scoring, live simulated telemetry, historical analytics, and a leakage-guarded model evaluation suite.

---

## Dashboard Preview

| Fleet Overview Dashboard | Live Telemetry Monitoring |
| :---: | :---: |
| ![Fleet Overview](docs/images/01_overview_dashboard.png) | ![Live Monitoring](docs/images/03_live_monitoring_warning.png) |

| Single-Reading Prediction & Explainability | Model Evaluation & Feature Importance |
| :---: | :---: |
| ![Failure Prediction](docs/images/19_failure_prediction_v2_single_result.png) | ![Model Evaluation](docs/images/21_failure_prediction_v2_confusion_feature_imp.png) |

---

## Quickstart (Local Setup)

    git clone https://github.com/chittem-charan-raj/SmartEquip-AI.git
    cd SmartEquip-AI
    python -m venv .venv
    # Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt

    # Run automated test suite (22 integration & ML tests)
    python -m pytest -v

    # Start FastAPI backend (port 8000)
    uvicorn api.main:app --reload

    # Start Streamlit dashboard (port 8501)
    streamlit run dashboard/app.py

## System Architecture & MLOps Pipeline

```mermaid
flowchart LR
    A[Industrial / Bearing / Hydraulic Telemetry] --> B[Preprocessing & Feature Engineering]
    B --> C[Isolation Forest Anomaly Engine]
    B --> D[Random Forest Failure Classifier]
    B --> E[RUL & Health Index Forecaster]
    C & D & E --> F[(SQLite Telemetry, Alerts & Audit DB)]
    F --> G[Covariate Drift Monitor: PSI & KS-Test]
    G -->|Significant Drift| H[RBAC-Gated Candidate Retrainer]
    H --> F
    F --> I[10-Page Streamlit Console & Automated Reports]
```

### Quickstart with Docker Compose
```bash
docker compose up --build
```
- **Streamlit Console:** http://localhost:8501
- **FastAPI REST Service:** http://localhost:8000/docs
