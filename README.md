# SmartEquip AI — Equipment Health Monitoring & Anomaly Detection Platform

SmartEquip AI is an end-to-end industrial equipment analytics, anomaly detection, failure prediction, and health monitoring prototype built with Python, Scikit-learn, Plotly, Streamlit, SQLite, and Joblib on the **AI4I 2020 Predictive Maintenance Dataset**.

## Key Features
- **Data Analytics & Validation**: Schema validation, missing-value & duplicate checks (no fabricated sensor values), statistical summaries, distribution plots, correlation heatmaps, and failure breakdown visualizations.
- **Unsupervised Anomaly Detection (Isolation Forest)**: Flags unusual multivariate sensor operating patterns with decision scores and a normalized relative anomaly index — explicitly distinguished from physical failure confirmation.
- **Supervised Failure Prediction (Random Forest)**: Stratified train/test split, class-imbalance handling (`class_weight="balanced_subsample"`), leak-free preprocessing (explicitly excluding `UDI`, `Product ID`, `Machine failure`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`), and full evaluation metrics (Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix).
- **Explainable Health Assessment**: Classifies equipment into `Normal`, `Warning`, or `Critical` using configurable profile thresholds and model outputs, returning exact rule reasons for every decision.
- **Configurable Equipment Profiles**: Includes `industrial_machines` (AI4I-backed) plus configurable template profiles (`hydraulic_systems`, `bearing_systems`) where ML inference stays safely disabled until domain datasets are added.
- **Simulated Live Monitoring**: Dataset-driven telemetry playback with Start/Stop/Step controls, live status updates, anomaly logging, and alert generation.
- **SQLite Persistence & Downloadable Reports**: Persists equipment, monitoring history, anomaly snapshots, alerts, and user settings, with Markdown, HTML, and CSV report exports.

## Project Structure
```text
SmartEquip_AI/
├── data/
│   ├── raw/ai4i2020.csv
│   ├── processed/
│   └── sample/
├── equipment_profiles/
│   ├── industrial_machines.json
│   ├── hydraulic_systems.json
│   ├── bearing_systems.json
│   └── profile_manager.py
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── anomaly_detection.py
│   ├── failure_prediction.py
│   ├── health_assessment.py
│   ├── analytics.py
│   ├── alert_manager.py
│   ├── database.py
│   ├── simulator.py
│   └── reporting.py
├── scripts/train_pipeline.py
├── dashboard/
│   ├── app.py
│   ├── components/
│   └── pages/
├── models/
├── database/
├── reports/
├── notebooks/
├── tests/
├── requirements.txt
└── README.md
```

## Setup & Execution

1. **Install dependencies** (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```

2. **Train ML models, generate sample/processed data, and initialize SQLite**:
   ```bash
   python scripts/train_pipeline.py
   ```

3. **Run automated tests**:
   ```bash
   pytest -v
   ```

4. **Launch the Streamlit dashboard**:
   ```bash
   streamlit run dashboard/app.py
   ```
