import argparse
import logging
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

from src.data import SPLIT_SEED, load_data, prepare_training_data, split_data
from src.evaluation import CV_FOLDS, cross_validate_model, evaluate_model
from src.features import DATA_PATH, FEATURE_NAMES, TARGET
from src.model import MODEL_PATH, save_model, train_model

logger = logging.getLogger(__name__)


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
