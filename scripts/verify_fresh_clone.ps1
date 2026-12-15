# Reproducible Fresh-Clone End-to-End Verification Script for SmartEquip AI
Write-Host "=== 1. Running Full Pytest Suite (ML, Leakage Audit, Monotonic Physics & Concurrency) ===" -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m pytest -v

Write-Host "
=== 2. Generating Dataset SHA-256 & Environment Provenance Manifest ===" -ForegroundColor Cyan
.\.venv\Scripts\python.exe -c "import json; from src.model_retrainer import get_environment_and_data_provenance; print(json.dumps(get_environment_and_data_provenance(), indent=2))"

Write-Host "
=== 3. Running Leakage-Free, Hydraulic Grouped Holdout & Supervised RUL Sequence Checks ===" -ForegroundColor Cyan
.\.venv\Scripts\python.exe -c "from src.leakage_audit import run_leakage_audit, verify_hydraulic_grouped_holdout; from src.rul_model import evaluate_supervised_rul_sequences; print('AI4I Audit:', run_leakage_audit()['status']); print('Hydraulic Grouped Audit:', verify_hydraulic_grouped_holdout()); print('RUL Unseen Sequences:', evaluate_supervised_rul_sequences())"

Write-Host "
=== 4. Launching Streamlit 10-Page Operations Console at http://localhost:8501 ===" -ForegroundColor Green
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
