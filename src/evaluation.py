import logging

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

from src.config import CV_FOLDS, SPLIT_SEED
from src.features import FEATURE_NAMES

logger = logging.getLogger(__name__)


def cross_validate_model(model: RandomForestClassifier, X_train: pd.DataFrame, y_train: pd.Series):
    # Give rows with identical feature values the same group ID, regardless of churn.
    profiles = X_train.groupby(FEATURE_NAMES).ngroup()

    # Keep matching profiles together and aim for a similar churn rate in each fold.
    splitter = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SPLIT_SEED)

    # Each fold gets a fresh copy of the model settings. The fitted trees aren't reused.
    # Train on four folds and score on the fifth, rotating until each fold has been scored.
    fold_scores = cross_val_score(
        model,
        X_train,
        y_train,
        groups=profiles,
        cv=splitter,
        scoring="f1",
        error_score="raise",
    )
    return fold_scores


def evaluate_model(model: RandomForestClassifier, X_test: pd.DataFrame, y_test: pd.Series):
    predictions = model.predict(X_test)

    # Overall share correct. Most customers stay, so accuracy alone can mislead.
    accuracy = accuracy_score(y_test, predictions)
    # Of customers flagged for outreach, how many actually left?
    precision = precision_score(y_test, predictions, zero_division=0)
    # Of all customers who left, how many did we flag?
    recall = recall_score(y_test, predictions, zero_division=0)
    # Balance precision and recall because false alarms and missed churners both matter.
    f1 = f1_score(y_test, predictions, zero_division=0)

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
    for name, value in metrics.items():
        logger.info(f"{name}: {value:.4f}")

    # Count actual outcomes by prediction. The off-diagonal counts show how many
    # customers we'd contact unnecessarily (top right) or miss (bottom left).
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    logger.info(f"Confusion matrix (rows = actual, columns = predicted, 0 = stayed, 1 = left):\n{matrix}")
    return metrics
