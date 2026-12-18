# SmartEquip AI

Equipment Health Monitoring, Predictive Maintenance, and Anomaly Detection Platform built with Streamlit, SQLite (WAL mode), and scikit-learn models.

## Overview

**SmartEquip AI** provides an end-to-end local monitoring workflow for industrial equipment profiles (with AI4I 2020 ML models for Industrial Machines and configurable templates for Hydraulic and Bearing profiles), RBAC session controls, failure/RUL analytics, and software-simulated real-time streaming.

No physical hardware sensors or Angular frontend are required: real-time ingestion is handled via software simulation (`src/sensor_simulator.py` and in-page controls on `Live Monitoring (Sim)`) writing into SQLite (`data/smartequip.db`).

## Key Modules & Pages

* **Dashboard Entrypoint:** `dashboard/app.py` (Streamlit multi-page app)
* **Live Monitoring (Sim):** `dashboard/pages/3_Live_Monitoring.py`
  * Equipment-keyed historical telemetry & ML signal charts (`get_monitoring_history`)
  * External simulator stream section (`telemetry_stream`) with start/stop/spike controls, interval selection, refresh/auto-refresh, spike flagging, and live `rpm` / `torque` / `wear` charting
* **Data Upload & Analysis:** `dashboard/pages/4_Data_Upload_and_Analysis.py`
* **Anomaly Detection:** `dashboard/pages/5_Anomaly_Detection.py`
* **External Simulator:** `src/sensor_simulator.py` (`synthetic_live` and CSV-replay stream writer into `telemetry_stream`)
* **Core Persistence & Simulation:** `src/database.py`, `src/simulator.py`, `data/smartequip.db`
* **Automated Test Suite:** `tests/` (`pytest`)

## Architecture Notes

* **Database Concurrency:** SQLite uses WAL mode (`PRAGMA journal_mode=WAL;`) and busy timeouts (`PRAGMA busy_timeout=5000;`) so background simulation writes and dashboard reads can coexist.
* **Schema Separation:** `telemetry_stream` stores raw/simulated stream rows (`id`, `ts`, `equipment_code`, `system_type`, `m_type`, `air_temp`, `proc_temp`, `rpm`, `torque`, `wear`, `source`), while equipment monitoring history tracks scored/historical rows for the upper charts.
* **Demo Framing:** Describe live ingestion as **software-simulated real-time monitoring** unless a hardware bridge script (e.g., serial/USB, MQTT, or Modbus) maps raw sensor frames into the AI4I feature schema.

## Setup & Run (Windows PowerShell 5.1)

Run commands from the repository root with the project virtual environment active:

```powershell
Set-Location C:\Users\imcha\Downloads\machine_learning_projects\SmartEquip_AI
.\.venv\Scripts\Activate.ps1
```

### 1. Start the Streamlit Dashboard (Terminal 1)

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Open the local URL printed in the terminal (e.g., `http://localhost:8501`, `8502`, or `8503` depending on port availability) and navigate to **Live Monitoring (Sim)**.

### 2. Run the External Simulator (Terminal 2 — Optional if Using In-Page Controls)

```powershell
.\.venv\Scripts\python.exe src\sensor_simulator.py
```

### 3. Verify Live SQLite Stream Growth (Terminal 3)

```powershell
.\.venv\Scripts\python.exe -c "import sqlite3; c=sqlite3.connect('data/smartequip.db'); print(c.execute('SELECT COUNT(*), MAX(id) FROM telemetry_stream').fetchone())"
Start-Sleep -Seconds 6
.\.venv\Scripts\python.exe -c "import sqlite3; c=sqlite3.connect('data/smartequip.db'); print(c.execute('SELECT COUNT(*), MAX(id) FROM telemetry_stream').fetchone())"
```

## Verification & Maintenance

```powershell
# Syntax & bytecode checks
.\.venv\Scripts\python.exe -m py_compile src\sensor_simulator.py dashboard\app.py
.\.venv\Scripts\python.exe -c "import ast, py_compile; p='dashboard/pages/3_Live_Monitoring.py'; ast.parse(open(p, encoding='utf-8').read()); py_compile.compile(p, doraise=True); print('3_Live_Monitoring OK')"

# Automated tests
.\.venv\Scripts\python.exe -m pytest -q

# Optional fresh-clone check
.\scripts\verify_fresh_clone.ps1
```

## Troubleshooting Notes

* **Table looks frozen on older timestamps:** Confirm you are viewing the **Live External Simulator Stream (`telemetry_stream`)** section on `Live Monitoring (Sim)` and that the browser tab matches the active Streamlit port.
* **SQLite timestamp compatibility:** If recreating `telemetry_stream` on older SQLite builds, prefer `julianday('now')` over `unixepoch('subsecond')`.
* **PowerShell quoting:** Use `@' ... '@ | .\.venv\Scripts\python.exe -` for multi-line Python checks instead of escaping quotes inside `python -c`.
* **Cleanup before commit:** Remove temporary `.bak` files (such as `3_Live_Monitoring.py.bak` or `3_Live_Monitoring.py.pre_chart.bak`) and stray artifacts before staging changes.

## Collaborators

* Charan Raj (`chittem-charan-raj`)
* Ruthvika
