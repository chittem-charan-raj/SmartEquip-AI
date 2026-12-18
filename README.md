<div align="center">

# ⚙️ SmartEquip AI

**Equipment Health Monitoring, Predictive Maintenance & Anomaly Detection Platform**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-WAL_Mode-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML_Models-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active-2EA44F?style=for-the-badge)

[Overview](#-overview) •
[Architecture](#-system-architecture) •
[Real-Time Flow](#-real-time-streaming-flow) •
[ML & Fleet Graphs](#-model-performance--fleet-overview) •
[Quick Start](#-quick-start-windows-powershell) •
[Troubleshooting](#-troubleshooting)

</div>

---

## 📌 Overview

**SmartEquip AI** is a local-first industrial health monitoring platform built with **Streamlit**, **SQLite (WAL mode)**, and **scikit-learn**. It combines fleet status tracking, anomaly detection, failure prediction, RUL/MLOps monitoring, and **software-simulated real-time telemetry streaming**—requiring no physical hardware sensors or external frontend frameworks.

> **Scope Notice:** Predictive ML models (Isolation Forest & Random Forest) are trained on the **AI4I 2020** dataset and apply to `industrial_machines` profiles (`CNC-MILL-01`, `LATHE-HVY-02`, `MILL-STD-03`). Hydraulic and Bearing profiles remain configurable templates.

---

## 🏗 System Architecture

The diagram below shows how the external simulator, in-page Streamlit controls, SQLite database (WAL mode), and ML modules interact:

```mermaid
flowchart TB
    subgraph SIM["🔄 Telemetry Simulation Layer"]
        EXT["src/sensor_simulator.py<br/>(synthetic_live & CSV replay)"]
        UICTRL["In-Page Controls<br/>(Start / Stop / Inject Spike)"]
    end

    subgraph DB["🗄️ SQLite Storage (data/smartequip.db | WAL Mode)"]
        TS[("telemetry_stream<br/>Raw live readings")]
        MH[("monitoring_history<br/>Scored & historical logs")]
        EQ[("equipment & alerts<br/>Fleet state & RBAC")]
    end

    subgraph ML["🧠 Analytics & ML Pipeline"]
        PREP["Preprocessing &<br/>Feature Engineering"]
        IF["Isolation Forest<br/>(Anomaly Detection)"]
        RF["Random Forest<br/>(Failure Prediction)"]
        RUL["RUL & Health Assessment"]
    end

    subgraph UI["🖥️ Streamlit Dashboard (dashboard/app.py)"]
        OV["Overview Dashboard"]
        LM["Live Monitoring (Sim)<br/>3_Live_Monitoring.py"]
        UP["Data Upload & Analysis<br/>4_Data_Upload_and_Analysis.py"]
        AD["Anomaly Detection<br/>5_Anomaly_Detection.py"]
        FP["Failure Prediction & RUL"]
    end

    EXT -->|"INSERT (PRAGMA busy_timeout=5000)"| TS
    UICTRL -->|"Background Thread INSERT"| TS
    TS -->|"ORDER BY id DESC LIMIT 25"| LM
    MH --> OV & LM & FP
    EQ --> OV & LM
    PREP --> IF & RF & RUL
    IF & RF & RUL --> AD & FP & UP
```

---

## ⚡ Real-Time Streaming Flow

Here is how a live reading moves from the simulator into the **Live Monitoring (Sim)** page:

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Sim as sensor_simulator.py / UI Worker
    participant DB as SQLite (telemetry_stream)
    participant UI as 3_Live_Monitoring.py

    User->>Sim: Start simulator (or click "Inject Spike")
    loop Every 1–5 seconds
        Sim->>DB: INSERT (rpm, torque, wear, air_temp, proc_temp, source)
        DB-->>Sim: Committed (WAL mode)
    end
    User->>UI: Click "Refresh Now" or enable "Auto-refresh (3s)"
    UI->>DB: SELECT * FROM telemetry_stream ORDER BY id DESC LIMIT 25
    DB-->>UI: Latest DataFrame + max(id)
    UI->>UI: Flag spikes (rpm > 2100 | torque > 60 | wear > 180)
    UI-->>User: Render live line_chart + SPIKE/NORMAL table
```

---

## 📊 Model Performance & Fleet Overview

### Random Forest Model Metrics (Held-Out AI4I 2020 Test Split)

```mermaid
xychart-beta
    title "RF Model Evaluation Metrics (Score %)"
    x-axis ["F1 Score", "ROC AUC"]
    y-axis "Percentage (%)" 0 --> 100
    bar [88, 98]
    line [88, 98]
```

### Fleet Health Status Distribution (Baseline Snapshot)

```mermaid
pie showData
    title Registered Equipment Fleet (6 Units)
    "Normal" : 4
    "Critical" : 2
    "Warning" : 0
```

---

## 🗂 Key Modules & Pages

| Layer | File Path | Purpose |
| :--- | :--- | :--- |
| **Entrypoint** | `dashboard/app.py` | Multi-page Streamlit navigation & RBAC session shell |
| **Live Monitoring** | `dashboard/pages/3_Live_Monitoring.py` | Historical charts + `telemetry_stream` live controls, spike flags & chart |
| **Data Upload** | `dashboard/pages/4_Data_Upload_and_Analysis.py` | Batch CSV upload, validation & exploratory analysis |
| **Anomaly Detection** | `dashboard/pages/5_Anomaly_Detection.py` | Isolation Forest scoring & anomaly inspection |
| **Simulator** | `src/sensor_simulator.py` | External `synthetic_live` / CSV-replay stream writer |
| **Database** | `src/database.py` & `data/smartequip.db` | SQLite WAL persistence, equipment & alert queries |
| **Tests** | `tests/` | Automated `pytest` suite (API, DB, pipeline, models) |

---

## 🚀 Quick Start (Windows PowerShell 5.1)

<details>
<summary><b>1. Activate Virtual Environment</b></summary>

```powershell
Set-Location C:\Users\imcha\Downloads\machine_learning_projects\SmartEquip_AI
.\.venv\Scripts\Activate.ps1
```
</details>

<details>
<summary><b>2. Start the Streamlit Dashboard (Terminal 1)</b></summary>

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```
Open the URL printed in the terminal (e.g., `http://localhost:8501`, `8502`, or `8503`) and go to **Live Monitoring (Sim)**.
</details>

<details>
<summary><b>3. Run the External Simulator (Terminal 2 — Optional)</b></summary>

You can either use the in-page **Start Sim** / **Inject Spike** buttons or run the standalone script:
```powershell
.\.venv\Scripts\python.exe src\sensor_simulator.py
```
</details>

<details>
<summary><b>4. Verify Live SQLite Growth (Terminal 3)</b></summary>

```powershell
.\.venv\Scripts\python.exe -c "import sqlite3; c=sqlite3.connect('data/smartequip.db'); print(c.execute('SELECT COUNT(*), MAX(id) FROM telemetry_stream').fetchone())"
Start-Sleep -Seconds 6
.\.venv\Scripts\python.exe -c "import sqlite3; c=sqlite3.connect('data/smartequip.db'); print(c.execute('SELECT COUNT(*), MAX(id) FROM telemetry_stream').fetchone())"
```
</details>

---

## 🧪 Verification & Maintenance

```powershell
# Syntax & bytecode checks
.\.venv\Scripts\python.exe -m py_compile src\sensor_simulator.py dashboard\app.py
.\.venv\Scripts\python.exe -c "import ast, py_compile; p='dashboard/pages/3_Live_Monitoring.py'; ast.parse(open(p, encoding='utf-8').read()); py_compile.compile(p, doraise=True); print('3_Live_Monitoring OK')"

# Run automated test suite
.\.venv\Scripts\python.exe -m pytest -q

# Optional fresh-clone check
.\scripts\verify_fresh_clone.ps1
```

---

## 🛠 Troubleshooting

<details>
<summary><b>Table looks frozen on older timestamps</b></summary>

* Confirm you are looking at the **Live External Simulator Stream (`telemetry_stream`)** section on `Live Monitoring (Sim)`.
* Make sure your browser tab matches the active Streamlit port (`8501` / `8502` / `8503`).
* Click **Refresh Now** or enable **Auto-refresh (3s)** to poll new rows.
</details>

<details>
<summary><b>SQLite timestamp compatibility</b></summary>

If recreating `telemetry_stream` on older SQLite builds, use `julianday('now')` instead of `unixepoch('subsecond')` as the default for `ts`.
</details>

<details>
<summary><b>PowerShell quoting errors with <code>python -c</code></b></summary>

Use a PowerShell here-string piped into Python instead of escaping nested quotes:
```powershell
@'
import sqlite3
c = sqlite3.connect("data/smartequip.db")
print(c.execute("SELECT COUNT(*), MAX(id) FROM telemetry_stream").fetchone())
'@ | .\.venv\Scripts\python.exe -
```
</details>

<details>
<summary><b>Cleanup before committing</b></summary>

Remove temporary `.bak` files (e.g., `3_Live_Monitoring.py.bak`, `3_Live_Monitoring.py.pre_chart.bak`) and stray artifacts before running `git add` / `git commit`.
</details>

---

## 👥 Collaborators

* **Charan Raj** (`chittem-charan-raj`)
* **Ruthvika**
