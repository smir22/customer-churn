import platform
import warnings
from importlib.metadata import version
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.data.sources import LocalArtifactDatasetSource


def log_runtime_versions(*packages: str) -> None:
    # Record what actually ran on this machine, including the Python interpreter.
    versions = {"python_version": platform.python_version()}
    for package in packages:
        versions[f"{package}_version"] = version(package)
    mlflow.set_tags(versions)


def log_dataset(data: pd.DataFrame,
                path: Path, context: str,
                target: str | None = None) -> None:

    # The source identifies the CSV. MLflow fingerprints the rows used for this step.
    source = LocalArtifactDatasetSource(uri=path.as_uri())

    # This schema describes observed rows. The serving signature is checked separately.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Hint: Inferred schema contains integer column",
            category=UserWarning,
            module=r"mlflow\.types\.utils",
        )
        dataset = mlflow.data.from_pandas(
            data,
            source=source,
            name=path.name,
            targets=target)
        mlflow.log_input(dataset, context=context)
