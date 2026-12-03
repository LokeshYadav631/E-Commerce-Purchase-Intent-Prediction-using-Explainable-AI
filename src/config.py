"""Single source of truth for paths, column groups and business assumptions."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "ecommerce_sessions.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

TARGET = "Converted"
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Integer-coded IDs are categories, NOT quantities (Region 3 is not "more" than Region 1).
CATEGORICAL_COLS = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType"]
RAW_NUMERIC_COLS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]
RAW_FEATURE_COLS = RAW_NUMERIC_COLS + CATEGORICAL_COLS + ["Weekend"]

# Engineered features (see src/features.py)
ENGINEERED_COLS = [
    "TotalPages",
    "TotalDuration",
    "AvgTimePerPage",
    "ProductPageShare",
    "ProductTimeShare",
    "AvgTimePerProductPage",
    "ExitBounceGap",
    "HasPageValue",
    "IsReturning",
    "ProductExitInteraction",
    "PageValueXProducts",
    "ValuePerExit",
]
# Dropped after Phase 1 statistical tests + Phase 2 CV ablation (no predictive gain)
LOW_VALUE_COLS = ("Weekend", "SpecialDay")
PAGEVALUE_DERIVED_COLS = ("PageValues", "HasPageValue", "PageValueXProducts", "ValuePerExit")

# Right-skewed, zero-heavy columns -> log1p then standardise
LOG_COLS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "PageValues",
    "TotalPages",
    "TotalDuration",
    "AvgTimePerPage",
    "AvgTimePerProductPage",
]
PLAIN_NUMERIC_COLS = [
    "BounceRates",
    "ExitRates",
    "SpecialDay",
    "ProductPageShare",
    "ProductTimeShare",
    "ExitBounceGap",
    "HasPageValue",
    "IsReturning",
    "Weekend",
    "ProductExitInteraction",
    "PageValueXProducts",
    "ValuePerExit",
]

# Business assumptions for the decision threshold (all editable; the dashboard has sliders).
VALUE_PER_CONVERSION = 40.0  # margin of one order
COST_PER_INTERVENTION = 2.0  # discount nudge / banner / remarketing cost per targeted session
NUDGE_SUCCESS_RATE = 0.25  # share of targeted buyers whose purchase is actually incremental

# MLflow experiment tracking (override with env vars, e.g. a remote server on AWS)
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "purchase-intent-xai")
MLFLOW_REGISTERED_MODEL = os.getenv("MLFLOW_REGISTERED_MODEL", "PurchaseIntentModel")
