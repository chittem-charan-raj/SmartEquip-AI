"""Tests for SQLite database CRUD, alert manager, simulator step, and reporting."""

from __future__ import annotations

from pathlib import Path

from src.data_loader import load_raw_ai4i_dataset
from src.database import (
    acknowledge_alert,
    add_equipment,
    get_alerts,
    get_all_settings,
    get_anomaly_records,
    get_monitoring_history,
    initialize_database,
    list_equipment,
    update_setting,
)
from src.reporting import generate_html_report, generate_markdown_report
from src.simulator import step_simulated_reading


def test_database_crud_and_settings(tmp_path: Path) -> None:
    db_file = tmp_path / "test_smartequip.db"
    initialize_database(db_path=db_file, seed_defaults=True)

    equipment = list_equipment(db_path=db_file)
    assert len(equipment) >= 3

    new_id = add_equipment(
        equipment_code="TEST-EQ-99",
        name="Test Milling Unit",
        profile_id="industrial_machines",
        machine_type="M",
        location="Test Bay",
        db_path=db_file,
    )
    assert new_id > 0

    update_setting("failure_prob_threshold", "0.45", db_path=db_file)
    settings = get_all_settings(db_path=db_file)
    assert settings["failure_prob_threshold"] == "0.45"


def test_simulator_step_persists_history_and_alerts(tmp_path: Path) -> None:
    db_file = tmp_path / "test_sim.db"
    initialize_database(db_path=db_file, seed_defaults=True)
    equipment = [e for e in list_equipment(db_path=db_file) if e["profile_id"] == "industrial_machines"][0]

    df, _ = load_raw_ai4i_dataset()
    failure_row = df[df["Machine failure"] == 1].iloc[0]

    result = step_simulated_reading(equipment, failure_row, db_path=db_file)
    assert result["history_id"] > 0
    assert result["health_status"] in {"Normal", "Warning", "Critical"}

    history = get_monitoring_history(equipment_id=int(equipment["id"]), db_path=db_file)
    assert len(history) == 1

    if result["alert_info"]["created_alert_ids"]:
        alerts = get_alerts(status="Active", db_path=db_file)
        assert len(alerts) >= 1
        acknowledge_alert(alerts[0]["id"], db_path=db_file)
        assert len(get_alerts(status="Active", db_path=db_file)) == len(alerts) - 1

    anomalies = get_anomaly_records(equipment_id=int(equipment["id"]), db_path=db_file)
    assert isinstance(anomalies, list)

    md = generate_markdown_report(list_equipment(db_path=db_file), history, get_alerts(status="All", db_path=db_file))
    html = generate_html_report(md, list_equipment(db_path=db_file), get_alerts(status="All", db_path=db_file))
    assert "SmartEquip AI" in md
    assert "<html" in html
