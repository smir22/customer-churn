import argparse
import logging
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, cross_val_score

from src.data import load_data, prepare_training_data
from src.features import DATA_PATH, FEATURE_NAMES, TARGET

logger = logging.getLogger(__name__)
MODEL_PATH = Path(__file__).resolve().parents[1] / "model.pkl"
SPLIT_SEED = 42  # Keep the same test profiles when comparing different forests.
CV_FOLDS = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a customer churn classifier.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--n-estimators", type=int, default=100, help="Number of trees")
    parser.add_argument("--max-depth", type=int, default=None, help="Maximum tree depth")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for the forest")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH, help="Output model file")
    return parser.parse_args()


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


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int,
    max_depth: int | None,
    random_state: int,
) -> RandomForestClassifier:

    model = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, random_state=random_state
    )
    model.fit(X_train, y_train)

    logger.info(f"Training completed with {model.n_estimators} trees")
    return model


def cross_validate_model(model: RandomForestClassifier, X_train: pd.DataFrame, y_train: pd.Series):
    profiles = X_train.groupby(FEATURE_NAMES).ngroup()

    # Keep matching profiles together and aim for a similar churn rate in each fold.
    splitter = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SPLIT_SEED)

    # Each fold gets a fresh copy of the model settings. The fitted trees aren't reused.
    # Train on four folds and score on the fifth, rotating until each fold has been scored.
    return cross_val_score(
        model,
        X_train,
        y_train,
        groups=profiles,
        cv=splitter,
        scoring="f1",
        error_score="raise",
    )


def evaluate_model(model: RandomForestClassifier, X_test: pd.DataFrame, y_test: pd.Series):
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
    }
    for name, value in metrics.items():
        logger.info(f"{name}: {value:.4f}")

    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    logger.info(f"Confusion matrix (rows = actual, columns = predicted, 0 = stayed, 1 = left):\n{matrix}")
    return metrics


def save_model(model: RandomForestClassifier, path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info(f"Model saved to {path}")


def load_model(path: Path = MODEL_PATH) -> RandomForestClassifier:
    return joblib.load(path)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()

    raw_data = load_data(DATA_PATH)
    data = prepare_training_data(raw_data)

    X = data[FEATURE_NAMES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Require the tracking URI so a missing export doesn't create a local run by mistake.
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment("customer-churn")

    # Keep the parameters, metrics and saved model together under one run ID.
    with mlflow.start_run() as run:
        logger.info(f"MLflow run: {run.info.run_id}")

        # Record both seeds so we can reproduce the data split and the forest.
        mlflow.log_params({
            "n_estimators": args.n_estimators,
            "max_depth": args.max_depth,
            "random_state": args.random_state,
            "split_seed": SPLIT_SEED,
            "cv_folds": CV_FOLDS,
        })

        # This forest uses all the training rows and is the one we save for serving.
        model = train_model(
            X_train, y_train,
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            random_state=args.random_state,
        )

        # Record the individual folds as steps in one MLflow run.
        scores = cross_validate_model(model, X_train, y_train)
        for fold, score in enumerate(scores, start=1):
            logger.info(f"Fold {fold}/{CV_FOLDS} F1: {score:.4f}")
            mlflow.log_metric("cv_f1", score, step=fold)

        # Compare runs by mean F1. The standard deviation shows how much the scores vary.
        logger.info(f"CV F1 mean: {scores.mean():.4f} | Standard deviation: {scores.std():.4f}")
        mlflow.log_metrics({"cv_f1_mean": scores.mean(), "cv_f1_std": scores.std()})

        # Keep the test metrics separate from the scores used to compare runs.
        metrics = evaluate_model(model, X_test, y_test)
        mlflow.log_metrics(metrics)

        # Use a few examples to record the input columns and prediction type for serving.
        sample = X_train.head(5)

        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(sample, model.predict(sample)),
            input_example=sample.head(1),
            # Skops needs to recognise the tree objects inside our own random forest.
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        # Keep a local copy for quick checks alongside the model logged in MLflow.
        save_model(model, args.model_path)


if __name__ == "__main__":
    main()
