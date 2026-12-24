import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.features import FEATURE_NAMES, TARGET, normalize_column

logger = logging.getLogger(__name__)
SPLIT_SEED = 42  # Keep the same test profiles when comparing different forests.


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


def split_data(X: pd.DataFrame, y: pd.Series):
    # Give identical feature profiles the same ID, even when their churn labels differ.
    profiles = X.groupby(FEATURE_NAMES).ngroup()

    # Hold out 30% of the profiles once. Only the training set goes into the five folds.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=SPLIT_SEED
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=profiles)
    )
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    # Both sets need examples of customers who stayed and customers who left.
    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError("Both splits must contain churners and non-churners")

    logger.info(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
    return X_train, X_test, y_train, y_test
