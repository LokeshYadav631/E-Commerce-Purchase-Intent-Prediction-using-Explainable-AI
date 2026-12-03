"""Step 1 - data collection & validation. Step 2 - cleaning."""

import logging
from pathlib import Path

import pandas as pd

from src import config

logger = logging.getLogger(__name__)
EXPECTED = set(config.RAW_FEATURE_COLS) | {config.TARGET}


def load_data(path: Path = config.DATA_PATH) -> pd.DataFrame:
    """Load the session CSV and fail loudly if it is missing or malformed."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    df = pd.read_csv(path)
    missing = EXPECTED - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")
    logger.info("Loaded %d rows x %d columns from %s", df.shape[0], df.shape[1], path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates, report missing values, fix dtypes."""
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    logger.info("Removed %d duplicate rows", n0 - len(df))
    logger.info("Missing cells: %d (imputed inside the pipeline if any)", int(df.isna().sum().sum()))
    df["Weekend"] = df["Weekend"].astype(int)
    df[config.TARGET] = df[config.TARGET].astype(int)
    return df
