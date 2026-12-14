# SmartEquip AI — Equipment Health & Predictive Analytics Report

**Generated:** 2026-12-14 05:00:12 UTC

## 1. Fleet Executive Summary
- **Registered Equipment Units:** 5
- **Units in Warning Status:** 1
- **Units in Critical Status:** 0
- **Monitoring Readings Analyzed:** 2
- **Statistical Anomalies Logged:** 0
- **Active Alerts:** 1

> **Methodological Note:** Isolation Forest anomaly detection identifies unusual multivariate sensor patterns and does not by itself prove a physical fault. Random Forest failure probabilities apply strictly to `industrial_machines` profiles backed by the AI4I 2020 dataset. Simulated monitoring entries are explicitly flagged.

## 2. Registered Equipment Status

| Code | Name | Profile | Type | Location | Current Status |
|---|---|---|---|---|---|
| CNC-MILL-01 | Primary CNC Milling Unit 01 | industrial_machines | M | Bay A - Precision Machining | Warning |
| LATHE-HVY-02 | Heavy Duty Lathe Unit 02 | industrial_machines | H | Bay A - Heavy Turning | Normal |
| MILL-STD-03 | Standard Production Mill 03 | industrial_machines | L | Bay B - General Line | Normal |
| HYD-PUMP-01 | Hydraulic Press Power Unit (Template) | hydraulic_systems | N/A | Bay C - Press Line | Normal |
| BRG-SHAFT-01 | Main Drive Bearing Assembly (Template) | bearing_systems | N/A | Bay D - Conveyor Drive | Normal |

## 3. Trained Model Evaluation Summary (Held-Out AI4I Test Split)
- **Random Forest Accuracy:** 0.9920
- **Random Forest Precision:** 0.9483
- **Random Forest Recall:** 0.8088
- **Random Forest F1-Score:** 0.8730
- **Random Forest ROC-AUC:** 0.9796
- **Random Forest PR-AUC:** 0.8873
- **Isolation Forest Test Anomaly Rate:** 3.55%

## 4. Recent Alerts (Latest 15)

| Timestamp | Equipment | Severity | Title | Status |
|---|---|---|---|---|
| 2026-12-14 05:00:11 | CNC-MILL-01 | Warning | CNC-MILL-01: Warning Equipment Health Status | Active |