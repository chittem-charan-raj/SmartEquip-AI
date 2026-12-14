"""Page 9: Downloadable Reports & Exports."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.theme import load_model_metadata, render_page_header  # noqa: E402
from src.config import REPORTS_DIR  # noqa: E402
from src.database import get_alerts, get_monitoring_history, list_equipment  # noqa: E402
from src.reporting import (  # noqa: E402
    generate_html_report,
    generate_markdown_report,
    monitoring_rows_to_csv_bytes,
    save_report_to_disk,
)

render_page_header(
    "Reports & Operational Exports",
    "Generate and download Markdown, HTML, and CSV fleet health, anomaly, and ML evaluation reports.",
)

equipment_list = list_equipment()
monitoring_rows = get_monitoring_history(limit=1000)
alerts = get_alerts(status="All", limit=500)
metadata = load_model_metadata()

md_report = generate_markdown_report(equipment_list, monitoring_rows, alerts, metadata)
html_report = generate_html_report(md_report, equipment_list, alerts)
csv_bytes = monitoring_rows_to_csv_bytes(monitoring_rows)

timestamp_slug = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.download_button(
        "⬇ Download Markdown Report (.md)",
        data=md_report.encode("utf-8"),
        file_name=f"smartequip_report_{timestamp_slug}.md",
        mime="text/markdown",
        width="stretch",
    )
with c2:
    st.download_button(
        "⬇ Download HTML Report (.html)",
        data=html_report.encode("utf-8"),
        file_name=f"smartequip_report_{timestamp_slug}.html",
        mime="text/html",
        width="stretch",
    )
with c3:
    st.download_button(
        "⬇ Export Monitoring Log (.csv)",
        data=csv_bytes,
        file_name=f"smartequip_monitoring_{timestamp_slug}.csv",
        mime="text/csv",
        width="stretch",
    )
with c4:
    if st.button("💾 Archive Snapshot to reports/", width="stretch", type="primary"):
        md_path = save_report_to_disk(md_report, f"smartequip_report_{timestamp_slug}.md")
        html_path = save_report_to_disk(html_report, f"smartequip_report_{timestamp_slug}.html")
        st.success(f"Saved `{md_path.name}` and `{html_path.name}` to `reports/`.")

st.markdown("---")
st.subheader("Live Report Preview (Markdown)")
st.markdown(md_report)

saved_files = sorted(REPORTS_DIR.glob("*")) if REPORTS_DIR.exists() else []
if saved_files:
    st.markdown("---")
    st.subheader("Archived Reports in `reports/`")
    for f in saved_files:
        st.caption(f"• `{f.name}` ({f.stat().st_size:,} bytes)")
