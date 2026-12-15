# SmartEquip AI — Industrial Predictive Maintenance, Anomaly Detection & MLOps Platform

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Pipelines-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%26%20WebSockets-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-10--Page%20Console-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![SQLite](https://img.shields.io/badge/SQLite-Telemetry%20%26%20Audit%20Store-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Pytest](https://img.shields.io/badge/Pytest-29%20Passing-0A9EDC?logo=pytest&logoColor=white)](https://docs.pytest.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

**SmartEquip AI** is an end-to-end industrial equipment health monitoring, anomaly detection, root-cause fault diagnosis, and MLOps governance platform built with **FastAPI**, **WebSockets**, **SQLite**, **Scikit-Learn**, and **Streamlit**.

It connects real-time shop-floor sensor telemetry with actionable reliability engineering workflows—combining unsupervised outlier detection, calibrated failure classification, Saabas local tree-path feature attribution, Remaining Useful Life (RUL) prognostics, financial downtime ROI simulation, live covariate drift monitoring, closed-loop champion-vs.-challenger retraining with rollback, dataset/environment provenance manifests, and Role-Based Access Control (RBAC).

---

## Table of Contents
- [System Architecture & MLOps Pipeline](#system-architecture--mlops-pipeline)
- [Multi-Domain ML Pipelines & Held-Out Benchmarks](#multi-domain-ml-pipelines--held-out-benchmarks)
- [Core Engineering & MLOps Capabilities](#core-engineering--mlops-capabilities)
- [10-Page Operational Console](#10-page-operational-console)
- [Dashboard Preview](#dashboard-preview)
- [Repository Structure](#repository-structure)
- [Quickstart, Verification & Deployment](#quickstart-verification--deployment)

---

## System Architecture & MLOps Pipeline

```mermaid
flowchart TD
    A[Industrial Telemetry Streams<br/>AI4I 2020 · NASA IMS Bearing · UCI ZeMA Hydraulic] --> B[Physical Sensor Guardrails & Preprocessing<br/>Thermodynamic Bounds · Fold-Isolated StandardScaler]
    B --> C1[Isolation Forest<br/>Unsupervised Anomaly Index]
    B --> C2[Random Forest Classifier<br/>Failure Probability & Root-Cause Mode]
    B --> C3[Prognostic RUL & Sequence Evaluator<br/>Remaining Useful Life · Health Index · MAE/RMSE/R²]
    C2 --> D1[Local Feature Attribution<br/>Saabas Tree-Path Top-4 Contributions]
    C3 --> D2[Maintenance Cost & Downtime ROI Simulator<br/>Expected Risk Exposure & Net Preventive Savings]
    C1 & C2 & C3 --> E[(SQLite Persistence<br/>monitoring_history · anomaly_records · governance_audit_logs)]
    E --> F[Closed-Loop MLOps & Governance<br/>PSI/KS Drift Monitor · Champion-Challenger Retrainer · Rollback · RBAC · SHA-256 Provenance]
    F --> G[Verification & Validation Suite<br/>Leakage & Grouped Holdout Audit · Monotonic Stress Tests · Concurrent Load Tests]
    E & F & G --> H[FastAPI REST/WebSockets & 10-Page Streamlit Console]
```

---

## Multi-Domain ML Pipelines & Held-Out Benchmarks

All models enforce strict leakage-free evaluation—stripping row identifiers (`UDI`, `Product ID`) and target/subtype columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`, and UCI ZeMA subsystem labels/flags) prior to splitting, fitting scalers and encoders exclusively on training splits, and never using evaluation holdouts for hyperparameter tuning:

| Equipment Profile | Real Benchmark Dataset | Binary Failure Metrics (Held-Out Test Split) | Root-Cause Fault Diagnosis |
| :--- | :--- | :--- | :--- |
| **`industrial_machines`** | AI4I 2020 Predictive Maintenance (10,000 samples) | **Accuracy:** `0.9925` \| **F1:** `0.8800` \| **ROC-AUC:** `0.9803` \| **PR-AUC:** `0.8912` | 5 modes (`TWF`, `HDF`, `PWF`, `OSF`, `General`) — **Macro-F1:** `0.8596` |
| **`bearing_systems`** | NASA IMS Bearing (20 kHz run-to-failure snapshots) | **Accuracy:** `0.9510` \| **F1:** `0.8921` \| **ROC-AUC:** `0.9836` | Unsupervised Isolation Forest + Supervised Random Forest |
| **`hydraulic_systems`** | UCI ZeMA Hydraulic Rig (2,205 multi-sensor cycles) | **Accuracy:** `1.0000` \| **F1:** `1.0000` \| **ROC-AUC:** `1.0000` *(Stepped actuator regimes; grouped run-block holdout verified via `GroupShuffleSplit`)* | 5 component modes (`Cooler`, `Valve`, `Pump Leakage`, `Accumulator`, `Multi-Component`) — **Macro-F1:** `0.9423` |

---

## Core Engineering & MLOps Capabilities

### 1. Predictive Diagnostics, Local Attribution & RUL Prognostics
- **Dual-Model Health Engine (`src/anomaly_detection.py`, `src/failure_prediction.py`):** Pairs unsupervised Isolation Forest outlier scoring (`decision_score` + normalized `0–1` `anomaly_index`) with supervised Random Forest failure probability and root-cause fault classification, supporting `Normal`, `Warning`, `Critical`, and custom `Not Assessed` states for newly registered assets.
- **Local Feature Attribution (`src/explainability.py`):** Computes directional tree-path contributions (`Raises Risk (+)` vs. `Lowers Risk (-)`) across features and engineered ratios (`Wear_torque_strain`, `Temp_ratio`, `Air temperature [K]`, `Type_L`) for each prediction. Attributions reflect **statistical model influence** on predicted probability rather than standalone proof of physical root-cause causality, and are paired with physical bounds and domain checks.
- **Prognostic RUL & Sequence Validation (`src/rul_model.py`):** Provides real-time Remaining Useful Life (`estimated_rul_hours`), asset Health Index (`%`), and recommended maintenance windows alongside `evaluate_supervised_rul_sequences()`, which trains a `RandomForestRegressor` on run-to-failure trajectories ($\mathrm{RUL}(t) = \max(0, T_{\mathrm{failure}} - t)$) using `GroupShuffleSplit` across unseen asset sequences and reports **MAE (hours)**, **RMSE (hours)**, and $R^2$.

### 2. Financial ROI Simulation, Provenance & Closed-Loop MLOps Governance
- **Maintenance Cost & Downtime ROI Simulator (`dashboard/pages/10_RUL_and_MLOps.py`):** Translates failure probability into financial metrics—computing Expected Unplanned Risk Exposure ($\mathrm{Failure\ Probability} \times \mathrm{Unplanned\ Breakdown\ Loss}$), Net Preventive Savings, cost-avoidance multiples, and intervention recommendations (`Schedule Window Now` vs. `Continue Monitoring`).
- **Covariate Drift Detection (`src/drift_monitor.py`):** Evaluates live SQLite telemetry windows against baseline distributions using **Population Stability Index (PSI)** and **Two-Sample Kolmogorov-Smirnov (KS)** tests.
- **Champion-vs.-Challenger Retraining, Frozen Holdout & Rollback (`src/model_retrainer.py`):**
  - **Immutable Frozen Holdout:** Persists `frozen_train_split.csv` and `frozen_holdout_split.csv` (`80/20` stratified split) on first run so repeated retraining cycles evaluate both Champion and Challenger models on an untouched holdout set.
  - **Label-Status Quarantine:** Excludes unlabeled live telemetry (`unlabeled_rows_excluded`) from supervised training so unverified stream rows only feed drift and anomaly monitoring until verified labels exist.
  - **Quality Gates, Provenance & Rollback:** Enforces minimum F1 and ROC-AUC gates before RBAC-gated promotion (`MODEL_PROMOTION`), records SHA-256 dataset hashes and runtime library versions (`get_environment_and_data_provenance()`), archives timestamped backups (`models/backups/`), and supports one-click rollback (`rollback_to_previous_model()`).
- **RBAC & SQLite Audit Trail (`src/rbac.py`, `src/database.py`):** Enforces role-based permissions (`Viewer`, `Operator`, `Reliability Engineer`, `Admin`) and logs threshold updates, alert acknowledgements, model promotions, rollbacks, and report exports into `governance_audit_logs`.
- **Automated Governance Reporting (`src/reporting.py`):** Exports timestamped Markdown and HTML reports combining fleet KPIs, anomaly records, covariate drift diagnostics, and RBAC audit trails.

### 3. Scientific Verification, Physical Guardrails & Concurrency Testing
- **Data Leakage & Grouped Holdout Audit (`src/leakage_audit.py`):** Verifies zero target/subtype flag leakage (`TWF/HDF/PWF/OSF/RNF` and hydraulic condition/`stable_flag` columns), strict 80/20 stratified train/test index disjointness, fold-isolated `StandardScaler` fitting, and contiguous-block `GroupShuffleSplit` verification (`0` overlapping run blocks) for hydraulic cycles.
- **Real-World Physical & Monotonic Stress Validation (`src/real_world_validation.py`):** Enforces thermodynamic/mechanical bounds (`Process temperature >= Air temperature`, valid RPM/torque/wear ranges) and verifies monotonic risk escalation from nominal operation to incipient overstrain and severe thermal stress.
- **Concurrent Load & Fresh-Clone Verification (`tests/test_concurrent_load.py`, `scripts/verify_fresh_clone.ps1`):** Tests multi-threaded SQLite telemetry inserts and RBAC audit logging under concurrent worker threads alongside the full `pytest` suite and reproducible end-to-end verification script.

---

## 10-Page Operational Console

| # | Dashboard View | Module | Key Workflow |
| :-: | :--- | :--- | :--- |
| **1** | **Overview Dashboard** | `dashboard/app.py` | Fleet-wide KPIs, asset status distribution, and real-time operational summary |
| **2** | **Equipment Management** | `pages/2_Equipment_Management.py` | Asset registry CRUD with `Not Assessed` status handling for newly onboarded equipment |
| **3** | **Live Monitoring (Sim)** | `pages/3_Live_Monitoring.py` | Continuous sensor telemetry simulation loop with automatic SQLite persistence |
| **4** | **Data Upload & Analysis** | `pages/4_Data_Upload_and_Analysis.py` | Batch CSV ingestion, schema validation, and exploratory sensor distributions |
| **5** | **Anomaly Detection** | `pages/5_Anomaly_Detection.py` | Isolation Forest scoring, normalized anomaly index inspection, and outlier logging |
| **6** | **Failure Prediction** | `pages/6_Failure_Prediction.py` | Single & batch failure inference with **Top-4 Local Feature Attribution** charts |
| **7** | **Historical Analytics** | `pages/7_Historical_Analytics.py` | Queryable SQLite `monitoring_history` and `anomaly_records` inspection tables |
| **8** | **Alerts & Notifications** | `pages/8_Alerts_and_Notifications.py` | Severity-tiered operational alerts and RBAC-logged alert acknowledgements |
| **9** | **Reports** | `pages/9_Reports.py` | One-click Markdown & HTML governance report generation with live drift & audit logs |
| **10** | **RUL & MLOps** | `pages/10_RUL_and_MLOps.py` | RUL estimator & sequence metrics, **₹ Maintenance Cost & Downtime ROI Simulator**, PSI/KS drift monitor, Champion-vs.-Challenger retrainer & rollback, RBAC audit log, and Leakage/Physics verification panels |

---

## Dashboard Preview

| Fleet Overview Dashboard | Live Telemetry Monitoring |
| :---: | :---: |
| ![Fleet Overview Dashboard](docs/screenshots/overview.png) | ![Live Telemetry Monitoring](docs/screenshots/live_monitoring.png) |

| Single-Reading Prediction & Explainability | RUL, ROI Simulator & MLOps Governance |
| :---: | :---: |
| ![Single-Reading Prediction & Explainability](docs/screenshots/failure_prediction.png) | ![RUL & MLOps Governance](docs/screenshots/rul_mlops.png) |

---

## Repository Structure

```text
SmartEquip_AI/
├── api/                                # FastAPI REST & WebSocket telemetry service
├── dashboard/
│   ├── app.py                          # Main multipage navigation entry point
│   └── pages/                          # 10 interactive Streamlit operational views
├── data/
│   └── raw/                            # AI4I 2020 predictive maintenance benchmark dataset
├── database/
│   └── smartequip.db                   # SQLite store (telemetry, anomalies, RBAC audit logs)
├── models/                             # Serialized preprocessor, IF/RF artifacts, frozen splits & provenance
├── scripts/
│   └── verify_fresh_clone.ps1          # Reproducible end-to-end verification & launch script
├── src/
│   ├── anomaly_detection.py            # Unsupervised Isolation Forest scoring
│   ├── database.py                     # SQLite CRUD, monitoring history & RBAC audit helpers
│   ├── drift_monitor.py                # PSI & two-sample KS-test covariate drift detection
│   ├── explainability.py               # Local per-prediction feature attribution
│   ├── failure_prediction.py           # Supervised failure & root-cause fault diagnosis
│   ├── leakage_audit.py                # Split disjointness, scaler isolation & grouped holdout audit
│   ├── model_retrainer.py              # Champion-vs.-challenger retraining, quality gates, rollback & provenance
│   ├── rbac.py                         # Role-based access control policy enforcement
│   ├── real_world_validation.py        # Thermodynamic bounds & monotonic stress validation
│   ├── reporting.py                    # Markdown & HTML governance report builder
│   └── rul_model.py                    # Prognostic RUL estimator & sequence validation
├── tests/                              # 29 automated pytest ML, integration, concurrency & validation tests
├── Dockerfile                          # Production container image definition
├── docker-compose.yml                  # Multi-service orchestration configuration
└── requirements.txt                    # Pinned Python dependencies
```

---

## Quickstart, Verification & Deployment

### 1. Local Environment Setup
```bash
git clone https://github.com/chittem-charan-raj/SmartEquip-AI.git
cd SmartEquip-AI
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Automated Tests & Reproducible Verification (`29 Passing Tests`)
```bash
python -m pytest -v

# Windows PowerShell — full verification suite + provenance + Streamlit launch:
.\scripts\verify_fresh_clone.ps1
```

### 3. Run FastAPI Backend & Streamlit Console
```bash
# Terminal 1 — Start FastAPI REST & WebSocket server (port 8000):
uvicorn api.main:app --reload

# Terminal 2 — Start 10-Page Streamlit dashboard (port 8501):
python -m streamlit run dashboard/app.py
```
- **Streamlit Operations Console:** `http://localhost:8501`
- **FastAPI Interactive Docs:** `http://localhost:8000/docs`
- **WebSocket Telemetry Stream:** `ws://localhost:8000/ws/telemetry/{equipment_id}`

### 4. One-Command Docker Compose Deployment
```bash
docker compose up --build -d
```
- **Streamlit Console:** `http://localhost:8501`
- **FastAPI REST Service:** `http://localhost:8000/docs`
