# SmartEquip AI — Equipment Health Monitoring & Anomaly Detection Platform

SmartEquip AI is an end-to-end industrial equipment analytics, anomaly detection, failure prediction, root-cause fault diagnosis, and health monitoring platform built with Python, Scikit-learn, FastAPI, Streamlit, Plotly, SQLite, and Joblib.

## Key Features
- **FastAPI REST + WebSocket Backend (`api/`)**: Production API with Swagger docs at `/docs`, CORS configured for Angular (`http://localhost:4200`), single & batch prediction, local prediction explainability, root-cause diagnosis, alert/settings management, report exports, and live WebSocket telemetry (`/ws/telemetry/{equipment_id}`). See [docs/API_CONTRACT.md](docs/API_CONTRACT.md).
- **Multi-Class Root-Cause Fault Diagnosis & Local Explainability (`src/failure_prediction.py`)**: Secondary Random Forest classifier (`models/fault_diagnosis_rf.joblib`) trained strictly on confirmed AI4I failure rows to diagnose `TWF`, `HDF`, `PWF`, `OSF`, or `General / Multi-Factor Fault`, plus deterministic tree-path local feature contributions (`explain_single_prediction`).
- **Dual ML-Supported Equipment Profiles (`equipment_profiles/`)**:
  - `industrial_machines`: Powered by the AI4I 2020 Predictive Maintenance Dataset (Isolation Forest + Random Forest + Fault Diagnosis).
  - `bearing_systems`: Powered by calibrated rolling-element bearing vibration models (`src/bearing_model.py`, `models/bearing_*.joblib`).
  - `hydraulic_systems`: Intentionally kept `"ml_supported": false` to demonstrate safe profile gating when no domain dataset is loaded.
- **9-Page Streamlit Analytics Prototype (`dashboard/`)**: Preserved interactive dashboard for exploratory analysis, simulated monitoring, anomaly inspection, model evaluation, alerts, and reports.
- **SQLite Persistence & Downloadable Reports**: Persists equipment, monitoring history, anomaly snapshots, alerts, and settings, with Markdown, HTML, and CSV exports.

## Project Structure
```text
SmartEquip_AI/
├── api/
│   ├── main.py                # FastAPI REST + WebSocket server
│   └── schemas.py             # Pydantic v2 request/response models
├── docs/
│   └── API_CONTRACT.md        # Angular frontend handoff specification
├── data/
│   ├── raw/ai4i2020.csv
│   ├── processed/
│   └── sample/
├── equipment_profiles/
│   ├── industrial_machines.json
│   ├── bearing_systems.json
│   ├── hydraulic_systems.json
│   └── profile_manager.py
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── anomaly_detection.py
│   ├── failure_prediction.py  # Binary RF, Fault Diagnosis RF, Tree-path explainability
│   ├── bearing_model.py       # Bearing vibration generator, validator, ISO + RF pipeline
│   ├── health_assessment.py
│   ├── analytics.py
│   ├── alert_manager.py
│   ├── database.py
│   ├── simulator.py
│   └── reporting.py
├── scripts/train_pipeline.py
├── dashboard/                 # Streamlit 9-page dashboard (preserved)
├── models/                    # Saved .joblib artifacts & model_metadata.json
├── database/                  # smartequip.db SQLite store
├── reports/
├── tests/
├── requirements.txt
└── README.md
```

## Setup & Execution

1. **Install dependencies** (in `.venv`):
   ```powershell
   pip install -r requirements.txt
   ```

2. **Train all ML models (AI4I + Fault Diagnosis + Bearing) and initialize SQLite**:
   ```powershell
   python scripts/train_pipeline.py
   ```

3. **Run the FastAPI backend (for Angular frontend integration)**:
   ```powershell
   uvicorn api.main:app --reload --port 8000
   ```
   Open Swagger UI at `http://localhost:8000/docs`.

4. **Launch the Streamlit dashboard (optional standalone Python UI)**:
   ```powershell
   streamlit run dashboard/app.py
   ```

5. **Run automated tests**:
   ```powershell
   python -m pytest -v
   ```
