import logging

import mlflow
import pandas as pd
from mlflow.entities import LoggedModel, LoggedModelStatus, Run
from mlflow.entities.model_registry import ModelVersion
from mlflow.tracking import MlflowClient

from src.config import EXPERIMENT_NAME, MODEL_ALIAS, MODEL_NAME, get_tracking_uri
from src.features import SAMPLE_ROW

logger = logging.getLogger(__name__)


def get_best_run(client: MlflowClient) -> Run:
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError(f"Train a model in the {EXPERIMENT_NAME} experiment first.")

    # Rank finished runs by mean validation F1. Use the newest run to break ties.
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED' AND metrics.cv_f1_mean >= 0 AND metrics.cv_f1_mean <= 1",
        order_by=["metrics.cv_f1_mean DESC", "attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise RuntimeError("No finished run has a valid mean CV F1 score.")

    best_run = runs[0]
    return best_run


def should_promote(client: MlflowClient, best_run: Run) -> bool:
    # On the first deployment there may be no registered model or alias yet.
    registered_models = client.search_registered_models(filter_string=f"name = '{MODEL_NAME}'")
    if not registered_models:
        return True

    registered_model = registered_models[0]
    if MODEL_ALIAS not in registered_model.aliases:
        return True

    # Follow the alias back to the training run that recorded the current score.
    current_version = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    current_run = client.get_run(current_version.run_id)

    best_run_f1 = best_run.data.metrics["cv_f1_mean"]
    current_f1 = current_run.data.metrics.get("cv_f1_mean")
    if current_f1 is None or not 0 <= current_f1 <= 1:
        raise RuntimeError(f"Version {current_version.version} has no valid mean CV F1 score.")

    logger.info(f"{MODEL_ALIAS} version {current_version.version} | Mean CV F1: {current_f1:.4f}")

    # Only promote a higher score. A tie keeps the current model in place.
    if best_run_f1 > current_f1:
        return True
    else:
        return False


def get_logged_model(client: MlflowClient, run: Run) -> LoggedModel:
    # MLflow 3 stores the model separately from the run that trained it.
    models = client.search_logged_models(
        experiment_ids=[run.info.experiment_id],
        filter_string=f"source_run_id = '{run.info.run_id}'",
    )
    for model in models:
        is_training_model = model.name == "model"
        is_ready = model.status == LoggedModelStatus.READY
        if is_training_model and is_ready:
            return model
    raise RuntimeError(f"Best run {run.info.run_name} has no ready model.")


def register_model(client: MlflowClient, model: LoggedModel) -> ModelVersion:
    # Reuse a version if a previous attempt registered it but failed to promote it.
    model_uri = f"models:/{model.model_id}"
    versions = client.search_model_versions(
        f"name = '{MODEL_NAME}' AND run_id = '{model.source_run_id}'"
    )
    for version in versions:
        # MLflow can store the logged model ID in the source URI or the model_id field.
        same_source = version.source == model_uri
        same_model_id = version.model_id == model.model_id
        if same_source or same_model_id:
            logger.info(f"Reusing version {version.version}")
            return version

    new_version = mlflow.register_model(model_uri, MODEL_NAME)
    return new_version


def promote_model(client: MlflowClient, candidate: ModelVersion) -> None:
    # Check the saved model can predict one customer before moving the alias.
    if candidate.status != "READY":
        raise RuntimeError(f"Version {candidate.version} is {candidate.status}.")

    candidate_uri = f"models:/{MODEL_NAME}/{candidate.version}"
    model = mlflow.pyfunc.load_model(candidate_uri)
    sample_customer = pd.DataFrame([SAMPLE_ROW])
    predictions = model.predict(sample_customer)

    if len(predictions) != 1:
        raise ValueError("Expected one churn prediction of 0 or 1.")

    predicted_churn = predictions[0]
    if predicted_churn not in (0, 1):
        raise ValueError("Expected one churn prediction of 0 or 1.")

    client.set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, candidate.version)
    logger.info(f"{MODEL_NAME}@{MODEL_ALIAS} -> version {candidate.version}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    tracking_uri = get_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    best_run = get_best_run(client)
    best_run_f1 = best_run.data.metrics["cv_f1_mean"]
    logger.info(f"Best run: {best_run.info.run_name} | Mean CV F1: {best_run_f1:.4f}")

    # Stop before looking up artifacts or registering a version if the score hasn't improved.
    promote_candidate = should_promote(client, best_run)
    if not promote_candidate:
        logger.info(f"No improvement. Keeping the current {MODEL_ALIAS} model.")
        return

    logged_model = get_logged_model(client, best_run)
    candidate = register_model(client, logged_model)
    promote_model(client, candidate)


if __name__ == "__main__":
    main()
