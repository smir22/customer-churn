import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

logger = logging.getLogger(__name__)
MODEL_PATH = Path(__file__).resolve().parents[1] / "model.pkl"


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int,
    max_depth: int | None,
    random_state: int,
) -> RandomForestClassifier:

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    model.fit(X_train, y_train)

    logger.info(f"Training completed with {model.n_estimators} trees")
    return model


def save_model(model: RandomForestClassifier, path: Path = MODEL_PATH) -> None:
    # Keep a local copy of the fitted forest for checks without an MLflow connection.
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info(f"Model saved to {path}")


def load_model(path: Path = MODEL_PATH) -> RandomForestClassifier:
    # Reload our trusted local copy to reproduce predictions without retraining.
    model = joblib.load(path)
    return model
