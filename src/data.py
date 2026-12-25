import hashlib
import logging
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.config import SPLIT_SEED
from src.features import FEATURE_NAMES, TARGET, normalize_column

logger = logging.getLogger(__name__)


def load_data_with_hash(path: str | Path) -> tuple[pd.DataFrame, str]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Data file not found: {path}")

    # Hash the same bytes we parse, even if the CSV is replaced during a run.
    csv_bytes = file_path.read_bytes()
    csv_sha256 = hashlib.sha256(csv_bytes).hexdigest()
    df = pd.read_csv(BytesIO(csv_bytes))
    logger.info(f"Loaded {len(df)} rows from {path}")
    return df, csv_sha256


def load_data(path: str | Path) -> pd.DataFrame:
    df, _ = load_data_with_hash(path)
    return df


def prepare_training_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=normalize_column)

    # Check for missing columns
    required_columns = FEATURE_NAMES + [TARGET]
    missing_columns = []
    for name in required_columns:
        if name not in df.columns:
            missing_columns.append(name)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")
    if not df.columns.is_unique:
        raise ValueError("Column names must be unique after normalization")

    # Attempt to convert every selected column into numerical values.
    selected_columns = df[required_columns]
    data = selected_columns.apply(pd.to_numeric, errors="raise")

    validate_training_data(data)
    return data


def validate_training_data(data: pd.DataFrame) -> None:
    # Checking for missing and infinite values
    values = data.to_numpy()
    finite_values = np.isfinite(values)
    if not finite_values.all():
        raise ValueError("Features and target must have no missing or infinite values")

    # Ensuring churn is true or false & nothing else
    churn_labels = set(data[TARGET])
    if churn_labels != {0, 1}:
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

    splits = splitter.split(X, y, groups=profiles)
    train_idx, test_idx = next(splits)

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # Both sets need examples of customers who stayed and customers who left.
    train_class_count = y_train.nunique()
    test_class_count = y_test.nunique()
    if train_class_count < 2 or test_class_count < 2:
        raise ValueError("Both splits must contain churners and non-churners")

    logger.info(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
    return X_train, X_test, y_train, y_test
