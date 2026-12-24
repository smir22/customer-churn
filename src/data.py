import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import FEATURE_NAMES, TARGET, normalize_column

logger = logging.getLogger(__name__)


def load_data(path: str | Path) -> pd.DataFrame:
    if not Path(path).is_file():
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df)} rows from {path}")
    return df


def prepare_training_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=normalize_column)

    # Check for missing columns
    required = FEATURE_NAMES + [TARGET]
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if not df.columns.is_unique:
        raise ValueError("Column names must be unique after normalization")

    # Attempt to convert every selected column into numerical values.
    data = df[required].apply(pd.to_numeric, errors="raise")

    validate_training_data(data)
    return data


def validate_training_data(data: pd.DataFrame) -> None:
    # Checking for missing and infinite values
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError("Features and target must have no missing or infinite values")

    # Ensuring churn is true or false & nothing else
    if set(data[TARGET]) != {0, 1}:
        raise ValueError("Churn must contain both 0 and 1 and no other values")
