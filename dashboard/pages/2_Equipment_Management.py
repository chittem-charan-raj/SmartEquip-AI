"""Page 2: Equipment Management & Configurable Profiles."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.theme import render_banner, render_page_header  # noqa: E402
from equipment_profiles.profile_manager import load_all_profiles, save_profile_thresholds  # noqa: E402
from src.database import add_equipment, delete_equipment, list_equipment  # noqa: E402

render_page_header(
    "Equipment Management & Category Profiles",
    "Manage equipment assets in SQLite and inspect or configure category profiles and operational thresholds.",
)

profiles = load_all_profiles()

tab_fleet, tab_profiles = st.tabs(["🏭 Registered Equipment Fleet", "⚙️ Equipment Profiles & Thresholds"])

with tab_fleet:
    col_list, col_add = st.columns([1.4, 1.0])
    with col_list:
        st.subheader("Equipment Registry (SQLite)")
        equipment = list_equipment()
        if equipment:
            eq_df = pd.DataFrame(equipment)[
                ["id", "equipment_code", "name", "profile_id", "machine_type", "location", "status", "created_at"]
            ]
            st.dataframe(eq_df, width="stretch", hide_index=True)

            with st.expander("Remove an Equipment Unit"):
                options = {f"{e['equipment_code']} — {e['name']}": e["id"] for e in equipment}
                selected_label = st.selectbox("Select unit to delete", list(options.keys()))
                if st.button("Delete Selected Equipment", type="secondary"):
                    delete_equipment(options[selected_label])
                    st.success(f"Removed {selected_label}.")
                    st.rerun()
        else:
            st.info("No equipment units registered yet.")

    with col_add:
        st.subheader("Register New Equipment")
        with st.form("add_equipment_form"):
            eq_code = st.text_input("Equipment Code*", placeholder="e.g., CNC-MILL-04")
            eq_name = st.text_input("Equipment Name*", placeholder="e.g., High-Speed CNC Router 04")
            profile_id = st.selectbox(
                "Equipment Category Profile*",
                list(profiles.keys()),
                format_func=lambda pid: profiles[pid]["display_name"],
            )
            machine_type = st.selectbox("Quality Grade / Type (AI4I)", ["L", "M", "H", "N/A"], index=1)
            location = st.text_input("Facility Location", value="Bay A - Machining")
            notes = st.text_area("Operational Notes", placeholder="Optional maintenance or sensor notes")
            submitted = st.form_submit_button("Register Equipment", type="primary")

            if submitted:
                try:
                    new_id = add_equipment(
                        equipment_code=eq_code,
                        name=eq_name,
                        profile_id=profile_id,
                        machine_type=machine_type,
                        location=location,
                        notes=notes,
                    )
                    st.success(f"Equipment '{eq_code}' registered (ID={new_id}).")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not register equipment: {exc}")

with tab_profiles:
    st.subheader("Configurable Equipment Category Profiles")
    selected_pid = st.selectbox(
        "Select Profile to Inspect / Configure",
        list(profiles.keys()),
        format_func=lambda pid: profiles[pid]["display_name"],
    )
    prof = profiles[selected_pid]

    if prof["ml_supported"]:
        render_banner(
            f"ML Supported: Backed by '{prof.get('dataset_source')}'. Both Isolation Forest and Random Forest models are active.",
            tone="info",
        )
    else:
        render_banner(
            f"ML Disabled (Configurable Template): {prof.get('unsupported_reason')}",
            tone="warning",
        )

    st.markdown(f"**Category:** {prof['category']}  \n**Description:** {prof['description']}")

    st.markdown("#### Defined Sensor Schema")
    sensor_df = pd.DataFrame(prof["sensor_fields"])
    st.dataframe(sensor_df, width="stretch", hide_index=True)

    st.markdown("#### Edit Operational Thresholds")
    thresholds = prof.get("thresholds", {})
    updated_thresholds = {}
    with st.form(f"threshold_form_{selected_pid}"):
        for metric_name, bounds in thresholds.items():
            st.markdown(f"**{metric_name}**")
            cols = st.columns(len(bounds))
            new_bounds = {}
            for idx, (bound_key, bound_val) in enumerate(bounds.items()):
                with cols[idx]:
                    new_bounds[bound_key] = st.number_input(
                        f"{metric_name} · {bound_key}",
                        value=float(bound_val),
                        format="%.4f" if abs(float(bound_val)) < 2 else "%.2f",
                        key=f"{selected_pid}_{metric_name}_{bound_key}",
                    )
            updated_thresholds[metric_name] = new_bounds

        if st.form_submit_button("Save Profile Thresholds", type="primary"):
            save_profile_thresholds(selected_pid, updated_thresholds)
            st.success(f"Updated thresholds saved to `equipment_profiles/{selected_pid}.json`.")
