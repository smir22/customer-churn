import os

# Training and registration share these names. Override them in the shell when needed.
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "customer-churn")
MONITORING_EXPERIMENT_NAME = os.getenv("MLFLOW_MONITORING_EXPERIMENT_NAME", "customer-churn-monitoring")
MODEL_NAME = os.getenv("MODEL_NAME", "customer-churn-predictor")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "production")

# Keep the same split and folds when comparing different forests.
SPLIT_SEED = 42
CV_FOLDS = 5


def get_tracking_uri() -> str:
    # Only scripts that connect to MLflow need the tracking server address.
    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    return tracking_uri
