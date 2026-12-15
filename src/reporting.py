"""Downloadable Markdown, HTML, and CSV report generation for SmartEquip AI."""

from __future__ import annotations

import html
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import REPORTS_DIR, ensure_directories




def _build_mlops_governance_section() -> str:
    """Build Section 5 summarizing covariate sensor drift and recent RBAC audit logs."""
    lines = ["", "## 5. Covariate Drift & RBAC Governance Audit Trail"]
    try:
        from pathlib import Path as _P
        import pandas as _pd
        from src.database import get_monitoring_history
        from src.drift_monitor import evaluate_feature_drift
        from src.preprocessing import RAW_NUMERIC_FEATURES
        from src.rbac import list_audit_events

        base_df = _pd.read_csv(next(_P("data/raw").glob("*.csv")))
        history = get_monitoring_history(limit=250)
        col_map = {
            "air_temp_k": "Air temperature [K]",
            "process_temp_k": "Process temperature [K]",
            "rotational_speed_rpm": "Rotational speed [rpm]",
            "torque_nm": "Torque [Nm]",
            "tool_wear_min": "Tool wear [min]",
        }
        live_rows = []
        for h in history:
            src = h.get("sensor_payload") if isinstance(h.get("sensor_payload"), dict) else h
            if "Torque [Nm]" in src:
                live_rows.append(src)
            elif "torque_nm" in src:
                live_rows.append({col_map[k]: src[k] for k in col_map if k in src})

        if len(live_rows) >= 5:
            live_df = _pd.DataFrame(live_rows)
            window_label = f"Live SQLite Telemetry ({len(live_df)} readings)"
        else:
            live_df = base_df.sample(150, random_state=42).copy()
            live_df["Torque [Nm]"] = live_df["Torque [Nm]"] * 1.12
            window_label = "Simulated Shift Probe (150 samples)"

        drift = evaluate_feature_drift(base_df, live_df, RAW_NUMERIC_FEATURES)
        lines.append(f"- **Drift Evaluation Window:** {window_label}")
        lines.append(f"- **Overall Covariate Drift Status:** {drift['overall_status']}")
        lines.append("")
        lines.append("| Feature | Baseline Mean | Live Mean | PSI | KS Statistic | p-Value | Status |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in drift["feature_reports"]:
            lines.append(
                f"| {r['feature']} | {r['baseline_mean']:.3f} | {r['live_mean']:.3f} | "
                f"{r['psi']:.4f} | {r['ks_statistic']:.4f} | {r['p_value']:.4f} | {r['drift_status']} |"
            )

        audits = list_audit_events(limit=10)
        lines.append("")
        lines.append("### Recent RBAC Governance Audit Events (Latest 10)")
        if audits:
            lines.append("")
            lines.append("| Timestamp | Actor | Role | Action | Target | Details |")
            lines.append("|---|---|---|---|---|---|")
            for a in audits:
                lines.append(
                    f"| {a['timestamp']} | {a['actor']} | {a['role']} | {a['action']} | {a['target']} | {a['details']} |"
                )
        else:
            lines.append("- No RBAC governance events recorded yet.")
    except Exception as exc:
        lines.append(f"- MLOps governance summary unavailable: {exc}")

    lines.append(_build_mlops_governance_section())
    return "\n".join(lines)


def generate_markdown_report(
    equipment_list: list[dict[str, Any]],
    monitoring_rows: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
    model_metadata: dict[str, Any] | None = None,
) -> str:
    """Build a structured Markdown operational & ML summary report."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    total_eq = len(equipment_list)
    active_alerts = sum(1 for a in alerts if a.get("status") == "Active")
    critical_eq = sum(1 for e in equipment_list if e.get("status") == "Critical")
    warning_eq = sum(1 for e in equipment_list if e.get("status") == "Warning")
    anomaly_count = sum(1 for r in monitoring_rows if r.get("is_anomaly") == 1)

    lines = [
        "# SmartEquip AI — Equipment Health & Predictive Analytics Report",
        "",
        f"**Generated:** {generated_at}",
        "",
        "## 1. Fleet Executive Summary",
        f"- **Registered Equipment Units:** {total_eq}",
        f"- **Units in Warning Status:** {warning_eq}",
        f"- **Units in Critical Status:** {critical_eq}",
        f"- **Monitoring Readings Analyzed:** {len(monitoring_rows)}",
        f"- **Statistical Anomalies Logged:** {anomaly_count}",
        f"- **Active Alerts:** {active_alerts}",
        "",
        "> **Methodological Note:** Isolation Forest anomaly detection identifies unusual multivariate sensor patterns and does not by itself prove a physical fault. Random Forest failure probabilities apply strictly to `industrial_machines` profiles backed by the AI4I 2020 dataset. Simulated monitoring entries are explicitly flagged.",
        "",
        "## 2. Registered Equipment Status",
        "",
        "| Code | Name | Profile | Type | Location | Current Status |",
        "|---|---|---|---|---|---|",
    ]
    for eq in equipment_list:
        lines.append(
            f"| {eq.get('equipment_code')} | {eq.get('name')} | {eq.get('profile_id')} | "
            f"{eq.get('machine_type')} | {eq.get('location')} | {eq.get('status')} |"
        )

    if model_metadata:
        rf = model_metadata.get("failure_classifier", {})
        iso = model_metadata.get("anomaly_detector", {})
        lines.extend(
            [
                "",
                "## 3. Trained Model Evaluation Summary (Held-Out AI4I Test Split)",
                f"- **Random Forest Accuracy:** {rf.get('accuracy', 0.0):.4f}",
                f"- **Random Forest Precision:** {rf.get('precision', 0.0):.4f}",
                f"- **Random Forest Recall:** {rf.get('recall', 0.0):.4f}",
                f"- **Random Forest F1-Score:** {rf.get('f1_score', 0.0):.4f}",
                f"- **Random Forest ROC-AUC:** {rf.get('roc_auc', 0.0):.4f}",
                f"- **Random Forest PR-AUC:** {rf.get('pr_auc', 0.0):.4f}",
                f"- **Isolation Forest Test Anomaly Rate:** {iso.get('anomaly_rate', 0.0) * 100:.2f}%",
            ]
        )

    lines.extend(["", "## 4. Recent Alerts (Latest 15)", ""])
    if alerts:
        lines.append("| Timestamp | Equipment | Severity | Title | Status |")
        lines.append("|---|---|---|---|---|")
        for a in alerts[:15]:
            lines.append(
                f"| {a.get('timestamp')} | {a.get('equipment_code')} | {a.get('severity')} | "
                f"{a.get('title')} | {a.get('status')} |"
            )
    else:
        lines.append("_No alerts recorded._")

    lines.append(_build_mlops_governance_section())
    return "\n".join(lines)


def generate_html_report(markdown_text: str, equipment_list: list[dict[str, Any]], alerts: list[dict[str, Any]]) -> str:
    """Render a clean, self-contained HTML report suitable for sharing or printing."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    eq_rows = "".join(
        f"<tr><td>{html.escape(str(e.get('equipment_code')))}</td>"
        f"<td>{html.escape(str(e.get('name')))}</td>"
        f"<td>{html.escape(str(e.get('profile_id')))}</td>"
        f"<td>{html.escape(str(e.get('location')))}</td>"
        f"<td><strong>{html.escape(str(e.get('status')))}</strong></td></tr>"
        for e in equipment_list
    )
    alert_rows = "".join(
        f"<tr><td>{html.escape(str(a.get('timestamp')))}</td>"
        f"<td>{html.escape(str(a.get('equipment_code')))}</td>"
        f"<td>{html.escape(str(a.get('severity')))}</td>"
        f"<td>{html.escape(str(a.get('title')))}</td>"
        f"<td>{html.escape(str(a.get('status')))}</td></tr>"
        for a in alerts[:20]
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>SmartEquip AI Report</title>
<style>
  body {{ font-family: Segoe UI, Arial, sans-serif; margin: 32px; color: #0f172a; background: #f8fafc; }}
  h1, h2 {{ color: #0f172a; }}
  .meta {{ color: #475569; margin-bottom: 20px; }}
  .note {{ background: #e0f2fe; border-left: 4px solid #0284c7; padding: 12px 16px; margin: 16px 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 16px 0; background: #ffffff; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; font-size: 13px; }}
  th {{ background: #1e293b; color: #f8fafc; }}
  pre {{ background: #0f172a; color: #e2e8f0; padding: 14px; border-radius: 6px; white-space: pre-wrap; }}
</style>
</head>
<body>
  <h1>SmartEquip AI — Health & Predictive Maintenance Report</h1>
  <div class="meta">Generated: {html.escape(generated_at)}</div>
  <div class="note">
    <strong>Transparency Note:</strong> Isolation Forest anomaly detection highlights unusual sensor patterns (not proven physical faults).
    Random Forest failure probabilities apply only to AI4I-supported <code>industrial_machines</code> profiles.
  </div>
  <h2>Registered Equipment</h2>
  <table>
    <thead><tr><th>Code</th><th>Name</th><th>Profile</th><th>Location</th><th>Status</th></tr></thead>
    <tbody>{eq_rows or '<tr><td colspan="5">No equipment registered.</td></tr>'}</tbody>
  </table>
  <h2>Recent Alerts</h2>
  <table>
    <thead><tr><th>Timestamp</th><th>Equipment</th><th>Severity</th><th>Title</th><th>Status</th></tr></thead>
    <tbody>{alert_rows or '<tr><td colspan="5">No alerts recorded.</td></tr>'}</tbody>
  </table>
  <h2>Full Markdown Summary</h2>
  <pre>{html.escape(markdown_text)}</pre>
</body>
</html>
"""


def save_report_to_disk(content: str, filename: str, reports_dir: Path | None = None) -> Path:
    """Write a generated report file into the reports/ directory."""
    ensure_directories()
    target_dir = reports_dir or REPORTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / filename
    path.write_text(content, encoding="utf-8")
    return path


def monitoring_rows_to_csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    """Serialize monitoring history rows to UTF-8 CSV bytes."""
    df = pd.DataFrame(rows)
    return df.to_csv(index=False).encode("utf-8")
