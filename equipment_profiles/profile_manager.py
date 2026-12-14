"""Loader, validator, and threshold configuration manager for equipment profiles."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from src.config import PROFILES_DIR

REQUIRED_PROFILE_KEYS = {
    "profile_id",
    "display_name",
    "category",
    "description",
    "ml_supported",
    "sensor_fields",
    "thresholds",
}


def load_all_profiles(profiles_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load and validate all JSON equipment profiles from the profiles directory."""
    directory = profiles_dir or PROFILES_DIR
    if not directory.exists():
        raise FileNotFoundError(f"Equipment profiles directory not found: {directory}")

    profiles: dict[str, dict[str, Any]] = {}
    for file_path in sorted(directory.glob("*.json")):
        with file_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        missing = REQUIRED_PROFILE_KEYS - set(data.keys())
        if missing:
            raise ValueError(
                f"Equipment profile '{file_path.name}' missing required keys: {sorted(missing)}"
            )
        profiles[data["profile_id"]] = data
    return profiles


def get_profile(profile_id: str, profiles_dir: Path | None = None) -> dict[str, Any]:
    """Retrieve a single equipment profile by ID."""
    profiles = load_all_profiles(profiles_dir)
    if profile_id not in profiles:
        raise KeyError(
            f"Unknown equipment profile '{profile_id}'. Available: {sorted(profiles.keys())}"
        )
    return deepcopy(profiles[profile_id])


def save_profile_thresholds(
    profile_id: str,
    updated_thresholds: dict[str, dict[str, float]],
    profiles_dir: Path | None = None,
) -> dict[str, Any]:
    """Update configurable threshold values inside a profile JSON file."""
    directory = profiles_dir or PROFILES_DIR
    profile_path = directory / f"{profile_id}.json"
    if not profile_path.exists():
        raise FileNotFoundError(f"Profile file not found: {profile_path}")

    with profile_path.open("r", encoding="utf-8") as fh:
        profile = json.load(fh)

    profile["thresholds"] = updated_thresholds
    with profile_path.open("w", encoding="utf-8") as fh:
        json.dump(profile, fh, indent=2)
    return profile
