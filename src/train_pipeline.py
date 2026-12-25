import argparse
import logging
import warnings
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

from src.config import CV_FOLDS, EXPERIMENT_NAME, SPLIT_SEED, get_tracking_uri
from src.data import load_data_with_hash, prepare_training_data, split_data
from src.evaluation import cross_validate_model, evaluate_model
from src.features import DATA_PATH, FEATURE_NAMES, TARGET
from src.model import MODEL_PATH, save_model, train_model
from src.tracking import log_dataset, log_runtime_versions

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
    parser.add_argument("--verbose", action="store_true", help="Show folds, confusion matrix and MLflow details")
    args = parser.parse_args()
    return args


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if verbose:
        return

    # Keep the pipeline summary visible and hide routine messages from helper modules.
    logging.getLogger("src").setLevel(logging.WARNING)
    logging.getLogger("mlflow").setLevel(logging.WARNING)

    # Training and the API both reject missing values, so integer inputs are safe here.
    warnings.filterwarnings(
        "ignore",
        message="Hint: Inferred schema contains integer column",
        category=UserWarning,
        module=r"mlflow\.types\.utils",
    )


def main():
    args = parse_args()
    configure_logging(args.verbose)

    raw_data, dataset_sha256 = load_data_with_hash(DATA_PATH)
    data = prepare_training_data(raw_data)

    X = data[FEATURE_NAMES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Require the tracking URI so a missing export doesn't create a local run by mistake.
    tracking_uri = get_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Keep the parameters, metrics and saved model together under one run ID.
    with mlflow.start_run(tags={"run_type": "training"}) as run:
        if args.verbose:
            logger.info(f"MLflow run: {run.info.run_id}")

        # Include the churn labels in each fingerprint so a corrected label is traceable.
        training_data = data.loc[X_train.index]
        test_data = data.loc[X_test.index]
        log_dataset(training_data, DATA_PATH, context="training", target=TARGET)
        log_dataset(test_data, DATA_PATH, context="test", target=TARGET)
        log_runtime_versions("mlflow", "pandas", "numpy", "scikit-learn", "skops", "joblib")

        # Record both seeds so we can reproduce the data split and the forest.
        mlflow.log_params({
            "dataset_sha256": dataset_sha256,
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
            if args.verbose:
                logger.info(f"Fold {fold}/{CV_FOLDS} F1: {score:.4f}")
            mlflow.log_metric("cv_f1", score, step=fold)

        # Compare runs by mean F1. The standard deviation shows how much the scores vary.
        cv_f1_mean = scores.mean()
        cv_f1_std = scores.std()
        logger.info(f"CV F1 mean: {cv_f1_mean:.4f} | Standard deviation: {cv_f1_std:.4f}")
        mlflow.log_metrics({"cv_f1_mean": cv_f1_mean, "cv_f1_std": cv_f1_std})

        # Keep the test metrics separate from the scores used to compare runs.
        metrics = evaluate_model(model, X_test, y_test)
        mlflow.log_metrics(metrics)
        if not args.verbose:
            logger.info(
                f"Test F1: {metrics['f1']:.4f} | Precision: {metrics['precision']:.4f} | "
                f"Recall: {metrics['recall']:.4f} | Accuracy: {metrics['accuracy']:.4f}"
            )

        # Use a few examples to record the input columns and prediction type for serving.
        sample = X_train.head(5)
        sample_predictions = model.predict(sample)
        signature = infer_signature(sample, sample_predictions)
        input_example = sample.head(1)

        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            input_example=input_example,
            # Skops needs to recognise the tree objects inside our own random forest.
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        # Keep a local copy for quick checks alongside the model logged in MLflow.
        save_model(model, args.model_path)

    logger.info(f"Training complete: {args.n_estimators} trees saved to {args.model_path.name}")


if __name__ == "__main__":
    main()
