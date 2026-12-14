# SmartEquip AI — Backend REST & WebSocket API Contract

This document provides the complete integration contract for the **Angular Frontend** connecting to the **SmartEquip AI FastAPI Backend**.

---

## 1. Starting the Backend Server

From the repository root (`SmartEquip_AI/`):

```powershell
# Activate virtual environment (Windows)
.\.venv\Scripts\Activate.ps1

# Ensure ML artifacts and SQLite DB are built (run once or after model updates)
python scripts/train_pipeline.py

# Start FastAPI server with hot reload
uvicorn api.main:app --reload --port 8000
```

- **Base URL:** `http://localhost:8000`
- **Interactive Swagger Docs:** `http://localhost:8000/docs`
- **OpenAPI JSON Schema:** `http://localhost:8000/openapi.json`
- **CORS Allowed Origins:** `http://localhost:4200`, `http://127.0.0.1:4200` (all methods & headers enabled, credentials allowed).

---

## 2. Supported Equipment Profiles & Sensor Schemas

| `profile_id` | `ml_supported` | Required `sensors` Keys |
|---|---|---|
| `industrial_machines` | `true` | `"Type"` (`"L"` \| `"M"` \| `"H"`), `"Air temperature [K]"`, `"Process temperature [K]"`, `"Rotational speed [rpm]"`, `"Torque [Nm]"`, `"Tool wear [min]"` |
| `bearing_systems` | `true` | `"RMS vibration [mm/s]"`, `"Peak-to-peak acceleration [g]"`, `"Bearing housing temperature [K]"`, `"Shaft speed [rpm]"`, `"Kurtosis"` |
| `hydraulic_systems` | `false` | Template only. Prediction & simulation endpoints return **HTTP 400** explaining that no hydraulic dataset is loaded. |

---

## 3. REST Endpoints

### 3.1 `GET /api/health`
Check backend readiness, SQLite connection, loaded profiles, and all ML `.joblib` artifacts.

**Sample Response (`200 OK`):**
```json
{
  "status": "ok",
  "database_connected": true,
  "database_path": "C:\\...\\SmartEquip_AI\\database\\smartequip.db",
  "artifacts": {
    "ai4i_preprocessor": true,
    "ai4i_isolation_forest": true,
    "ai4i_random_forest": true,
    "ai4i_fault_diagnosis_rf": true,
    "bearing_preprocessor": true,
    "bearing_isolation_forest": true,
    "bearing_random_forest": true,
    "model_metadata": true
  },
  "profiles_loaded": ["bearing_systems", "hydraulic_systems", "industrial_machines"]
}
```

---

### 3.2 `GET /api/overview`
Returns fleet KPI counts, equipment list with latest statuses, profile definitions, and full ML evaluation metrics from `models/model_metadata.json`.

**Sample Response (`200 OK`):**
```json
{
  "kpis": {
    "total_equipment": 5,
    "normal_count": 5,
    "warning_count": 0,
    "critical_count": 0,
    "active_alerts": 0,
    "total_readings_logged": 12,
    "anomalies_logged": 2
  },
  "equipment": [
    {
      "id": 1,
      "equipment_code": "CNC-MILL-01",
      "name": "Primary CNC Milling Unit 01",
      "profile_id": "industrial_machines",
      "machine_type": "M",
      "location": "Bay A - Precision Machining",
      "status": "Normal",
      "notes": "Monitored via AI4I 2020 predictive maintenance pipeline.",
      "created_at": "2026-12-14 06:29:55"
    }
  ],
  "profiles": { "...": "..." },
  "model_metadata": {
    "failure_classifier": { "accuracy": 0.9925, "precision": 0.9649, "recall": 0.8088, "f1_score": 0.88, "roc_auc": 0.9803 },
    "fault_diagnosis_classifier": { "accuracy": 0.9265, "macro_f1": 0.8596 },
    "bearing_pipeline": { "failure_classifier": { "accuracy": 1.0, "f1_score": 1.0 } }
  }
}
```

---

### 3.3 Equipment CRUD (`/api/equipment`)

- **`GET /api/equipment`** — Returns `EquipmentResponse[]`.
- **`POST /api/equipment`** (`201 Created`) — Registers a new equipment asset.
  ```json
  {
    "equipment_code": "CNC-MILL-04",
    "name": "CNC Machining Center 04",
    "profile_id": "industrial_machines",
    "machine_type": "M",
    "location": "Bay B",
    "notes": "Added from Angular UI"
  }
  ```
- **`DELETE /api/equipment/{equipment_id}`** (`200 OK` / `404 Not Found`) — Deletes unit and cascades history/alerts.
  ```json
  { "deleted": true, "equipment_id": 6 }
  ```

---

### 3.4 `POST /api/predict/single`
Runs preprocessing, Isolation Forest anomaly scoring, Random Forest failure prediction, local tree-path explainability (`top_contributors`), multi-class root-cause diagnosis (when `failure_probability >= threshold` for `industrial_machines`), and `assess_equipment_health()`. If `equipment_id` is passed and `persist: true`, logs to SQLite and triggers alerts.

**Request (`industrial_machines`):**
```json
{
  "profile_id": "industrial_machines",
  "equipment_id": 1,
  "persist": true,
  "sensors": {
    "Type": "L",
    "Air temperature [K]": 303.8,
    "Process temperature [K]": 311.9,
    "Rotational speed [rpm]": 1260,
    "Torque [Nm]": 66.0,
    "Tool wear [min]": 235
  }
}
```

**Request (`bearing_systems`):**
```json
{
  "profile_id": "bearing_systems",
  "equipment_id": 5,
  "persist": true,
  "sensors": {
    "RMS vibration [mm/s]": 8.1,
    "Peak-to-peak acceleration [g]": 11.4,
    "Bearing housing temperature [K]": 349.5,
    "Shaft speed [rpm]": 2150,
    "Kurtosis": 7.8
  }
}
```

**Sample Response (`200 OK`):**
```json
{
  "profile_id": "industrial_machines",
  "equipment_id": 1,
  "is_anomaly": true,
  "anomaly_label": "Anomalous",
  "decision_score": -0.0412,
  "anomaly_index": 0.6016,
  "failure_probability": 0.9412,
  "predicted_failure": 1,
  "prediction_label": "Failure Risk",
  "threshold_used": 0.5,
  "health_status": "Critical",
  "health_reasons": [
    "Torque [Nm] (66) >= critical high threshold (65)",
    "Tool wear [min] (235) >= critical high threshold (220)",
    "failure_probability (0.941) >= critical high threshold (0.65)"
  ],
  "assessment_basis": "Status 'Critical' determined by combining configurable sensor thresholds...",
  "root_cause_diagnosis": {
    "probable_fault_mode": "Overstrain Failure (OSF)",
    "confidence": 0.875,
    "class_probabilities": {
      "General / Multi-Factor Fault": 0.02,
      "Heat Dissipation Failure (HDF)": 0.035,
      "Overstrain Failure (OSF)": 0.875,
      "Power Failure (PWF)": 0.04,
      "Tool Wear Failure (TWF)": 0.03
    }
  },
  "top_contributors": [
    { "feature": "Wear_torque_strain", "value": 15510.0, "contribution": 0.3412 },
    { "feature": "Torque [Nm]", "value": 66.0, "contribution": 0.1984 },
    { "feature": "Tool wear [min]", "value": 235.0, "contribution": 0.1421 },
    { "feature": "Temp_diff_K", "value": 8.1, "contribution": 0.0815 }
  ],
  "engineered_features": {
    "Temp_diff_K": 8.1,
    "Mechanical_power_W": 8708.4948,
    "Wear_torque_strain": 15510.0,
    "Temp_ratio": 1.026662
  },
  "persisted_history_id": 13,
  "created_alert_ids": [4]
}
```

**Error Responses:**
- `400 Bad Request`: Unsupported profile (`hydraulic_systems`) or unknown `profile_id`.
- `422 Unprocessable Entity`: Missing or non-numeric required sensor fields.
- `404 Not Found`: Unknown `equipment_id`.

---

### 3.5 `POST /api/predict/batch`
Accepts `multipart/form-data` CSV upload (`file`) with query parameters `profile_id` (default `"industrial_machines"`) and optional `threshold`.

**Sample Response (`200 OK`):**
```json
{
  "profile_id": "industrial_machines",
  "total_rows_uploaded": 100,
  "valid_rows_scored": 100,
  "anomalies_detected": 12,
  "failures_predicted": 19,
  "threshold_used": 0.5,
  "status_counts": { "Normal": 72, "Warning": 11, "Critical": 17 },
  "rows": [ { "Type": "M", "failure_probability": 0.021, "health_status": "Normal", "..." : "..." } ]
}
```

---

### 3.6 `POST /api/simulator/step/{equipment_id}`
Advances one simulated reading (`industrial_machines` via AI4I 2020 stream, or `bearing_systems` via bearing benchmark stream), logs to SQLite, and creates alerts if `Warning`/`Critical`.

**Sample Response (`200 OK`):** Same structure as `SimulatorStepResponse` (includes `history_id`, `sensor_values`, `anomaly_index`, `failure_probability`, `health_status`, `root_cause_diagnosis`, `top_contributors`, `alert_info`).

---

### 3.7 `GET /api/history`
Query parameters:
- `equipment_id` (optional `int`)
- `health_status` (optional `"All" | "Normal" | "Warning" | "Critical"`)
- `is_simulated` (optional `bool`)
- `limit` (default `200`, max `1000`)

**Response (`200 OK`):** `{ "monitoring_history": [...], "anomaly_records": [...] }`

---

### 3.8 Alerts & Settings
- **`GET /api/alerts`** — Query params: `status` (`Active` | `Acknowledged` | `All`), `severity` (`All` | `Critical` | `Warning`), `equipment_id`, `limit`.
- **`POST /api/alerts/{alert_id}/acknowledge`** — `{ "acknowledged": true, "alert_id": 1 }`
- **`POST /api/alerts/acknowledge-all`** — `{ "acknowledged_count": 3 }`
- **`GET /api/settings`** — Returns key-value map from SQLite `settings`.
- **`PUT /api/settings`** — Body: `{ "settings": { "failure_prob_threshold": "0.45", "auto_generate_alerts": true } }`.

---

### 3.9 `GET /api/reports/export`
Query parameter: `format` = `"md"` | `"html"` | `"csv"` (default `"md"`).
Returns downloadable attachment with `Content-Disposition: attachment`.

---

## 4. WebSocket Live Telemetry (`WS /ws/telemetry/{equipment_id}`)

Connect from Angular using standard `WebSocket` (or RxJS `webSocket`):

```ts
const ws = new WebSocket('ws://localhost:8000/ws/telemetry/1');
ws.onmessage = (event) => {
  const frame = JSON.parse(event.data);
  console.log(frame.health_status, frame.failure_probability, frame.anomaly_index);
};
```

- Optional query parameter: `?interval=1.5` (seconds between frames, default `1.5`, range `0.05`–`10.0`).
- Note: Telemetry is clearly flagged with `"is_simulated": true`.
- If `equipment_id` does not exist or belongs to an unsupported profile (`hydraulic_systems`), the server sends `{"error": "..."}` and closes with code `1008`.
- Each frame pushes JSON matching `SimulatorStepResponse` plus `"timestamp"` (UTC string) and `"is_simulated": true`.
