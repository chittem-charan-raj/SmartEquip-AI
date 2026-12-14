"""Central configuration and path management for SmartEquip AI."""

from pathlib import Path

# Resolve project root reliably regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"

RAW_DATASET_PATH = RAW_DATA_DIR / "ai4i2020.csv"
PROCESSED_DATASET_PATH = PROCESSED_DATA_DIR / "ai4i2020_processed.csv"
SAMPLE_DATASET_PATH = SAMPLE_DATA_DIR / "ai4i2020_sample.csv"

MODELS_DIR = PROJECT_ROOT / "models"
ANOMALY_MODEL_PATH = MODELS_DIR / "isolation_forest.joblib"
FAILURE_MODEL_PATH = MODELS_DIR / "random_forest_failure.joblib"
FAULT_DIAGNOSIS_MODEL_PATH = MODELS_DIR / "fault_diagnosis_rf.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "feature_preprocessor.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

BEARING_RF_MODEL_PATH = MODELS_DIR / "bearing_rf.joblib"
BEARING_ISO_MODEL_PATH = MODELS_DIR / "bearing_iso.joblib"
BEARING_PREPROCESSOR_PATH = MODELS_DIR / "bearing_preprocessor.joblib"

HYDRAULIC_RF_MODEL_PATH = MODELS_DIR / "hydraulic_rf.joblib"
HYDRAULIC_ISO_MODEL_PATH = MODELS_DIR / "hydraulic_iso.joblib"
HYDRAULIC_FAULT_DIAGNOSIS_MODEL_PATH = MODELS_DIR / "hydraulic_fault_diagnosis_rf.joblib"
HYDRAULIC_PREPROCESSOR_PATH = MODELS_DIR / "hydraulic_preprocessor.joblib"

PROFILES_DIR = PROJECT_ROOT / "equipment_profiles"
DATABASE_DIR = PROJECT_ROOT / "database"
DATABASE_PATH = DATABASE_DIR / "smartequip.db"
REPORTS_DIR = PROJECT_ROOT / "reports"

# AI4I 2020 Schema Definitions
IDENTIFIER_COLUMNS = ["UDI", "Product ID"]
CATEGORICAL_FEATURE_COLUMNS = ["Type"]
NUMERIC_SENSOR_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
RAW_FEATURE_COLUMNS = CATEGORICAL_FEATURE_COLUMNS + NUMERIC_SENSOR_COLUMNS

TARGET_COLUMN = "Machine failure"
FAILURE_SUBTYPE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]

ENGINEERED_FEATURE_COLUMNS = [
    "Temp_diff_K",
    "Mechanical_power_W",
    "Wear_torque_strain",
    "Temp_ratio",
]

ALL_MODEL_INPUT_COLUMNS = RAW_FEATURE_COLUMNS + ENGINEERED_FEATURE_COLUMNS
REQUIRED_INFERENCE_COLUMNS = RAW_FEATURE_COLUMNS
VALID_MACHINE_TYPES = {"L", "M", "H"}

FAILURE_SUBTYPE_DESCRIPTIONS = {
    "TWF": "Tool Wear Failure",
    "HDF": "Heat Dissipation Failure",
    "PWF": "Power Failure",
    "OSF": "Overstrain Failure",
    "RNF": "Random Failure",
}


def ensure_directories() -> None:
    """Create runtime directories if they do not exist."""
    for directory in (
        PROCESSED_DATA_DIR,
        SAMPLE_DATA_DIR,
        MODELS_DIR,
        DATABASE_DIR,
        REPORTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
