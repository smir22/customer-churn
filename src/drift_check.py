import json
import os
from pathlib import Path

import mlflow
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.config import MONITORING_EXPERIMENT_NAME
from src.data import load_data_with_hash
from src.features import DRIFTED_PATH, FEATURE_NAMES, REFERENCE_PATH
from src.tracking import log_dataset, log_runtime_versions

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "drift_report.html"
SUMMARY_PATH = PROJECT_ROOT / "drift_summary.json"

# Flag the dataset when at least 10% of inputs drift (2 of our 12 features).
DATASET_DRIFT_THRESHOLD = 0.1


def get_drift_share(drift_metrics: list[dict]) -> float:
    # Find Evidently's dataset metric by name so the order of the metrics doesn't matter.
    for metric in drift_metrics:
        metric_name = metric["metric_name"]
        if metric_name.startswith("DriftedColumnsCount("):
            drift_share = metric["value"]["share"]
            return drift_share

    raise ValueError("Evidently did not return the share of drifted columns.")


def run_drift_check(reference_features: pd.DataFrame, current_features: pd.DataFrame) -> dict:
    data_drift_preset = DataDriftPreset(drift_share=DATASET_DRIFT_THRESHOLD)

    drift_report = Report([data_drift_preset], include_tests=True)
    drift_report_result = drift_report.run(
        reference_data=reference_features,
        current_data=current_features,
    )
    drift_report_result.save_html(str(REPORT_PATH))

    # Use the metrics for the overall drift share and the tests for individual feature names.
    drift_report_data = drift_report_result.dict()
    drift_share = get_drift_share(drift_report_data["metrics"])

    # A failed column test means Evidently detected a change in its distribution.
    drifted_features = []
    for drift_test in drift_report_data["tests"]:
        if drift_test["id"] == "drift" and drift_test["status"] == "FAIL":
            feature_name = drift_test["metric_config"]["params"]["column"]
            drifted_features.append(feature_name)

    if drift_share >= DATASET_DRIFT_THRESHOLD:
        dataset_drift = True
    else:
        dataset_drift = False

    return {
        "drifted_features": drifted_features,
        "share_of_drifted_columns": drift_share,
        "dataset_drift": dataset_drift,
    }


def log_drift_results(
    drift_summary: dict,
    reference_features: pd.DataFrame,
    current_features: pd.DataFrame,
    reference_sha256: str,
    current_sha256: str,
) -> None:
    mlflow.set_experiment(MONITORING_EXPERIMENT_NAME)
    # The current CSV is simulated, so this check doesn't describe live customers.
    with mlflow.start_run(tags={"run_type": "drift_detection", "data_source": "simulated"}):
        log_dataset(reference_features, REFERENCE_PATH, context="reference")
        log_dataset(current_features, DRIFTED_PATH, context="current")
        log_runtime_versions("mlflow", "pandas", "numpy", "scikit-learn", "evidently")

        mlflow.log_params({
            "reference_sha256": reference_sha256,
            "current_sha256": current_sha256,
            "dataset_drift_threshold": DATASET_DRIFT_THRESHOLD,
        })

        # MLflow metrics are numeric. Keep the original boolean in the JSON report.
        drifted_feature_count = len(drift_summary["drifted_features"])
        dataset_drift = int(drift_summary["dataset_drift"])
        mlflow.log_metrics({
            "share_of_drifted_columns": drift_summary["share_of_drifted_columns"],
            "drifted_feature_count": drifted_feature_count,
            "dataset_drift": dataset_drift,
        })
        mlflow.log_artifact(str(REPORT_PATH))
        mlflow.log_artifact(str(SUMMARY_PATH))


def main() -> None:
    reference_data, reference_sha256 = load_data_with_hash(REFERENCE_PATH)
    current_data, current_sha256 = load_data_with_hash(DRIFTED_PATH)
    reference_features = reference_data[FEATURE_NAMES]
    current_features = current_data[FEATURE_NAMES]

    drift_summary = run_drift_check(reference_features, current_features)
    drift_summary_json = json.dumps(drift_summary, indent=2)
    SUMMARY_PATH.write_text(drift_summary_json + "\n", encoding="utf-8")
    print(drift_summary_json)
    print(f"Saved {REPORT_PATH.name} and {SUMMARY_PATH.name}")

    # Keep the local check usable when the tracking server isn't configured.
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        print("MLFLOW_TRACKING_URI is unset. Skipping MLflow logging.")
        return

    mlflow.set_tracking_uri(tracking_uri)
    log_drift_results(
        drift_summary, reference_features, current_features, reference_sha256, current_sha256
    )


if __name__ == "__main__":
    main()
