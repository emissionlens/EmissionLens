"""Local smoke test for MLflow tracking and registry."""

from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from common.config import SMOKE_INPUT
from ml.evaluate import predict_co
from ml.tracking import track_training


def main():
    with TemporaryDirectory(
        ignore_cleanup_errors=True
    ) as directory:

        root = Path(directory).resolve()

        tracking_uri = (
            f"sqlite:///{(root / 'mlflow.db').as_posix()}"
        )

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)

        experiment_name = "EmissionLens-Local-Test"
        model_name = "EmissionLens-Registry-Test"

        mlflow.create_experiment(
            experiment_name,
            artifact_location=(root / "artifacts").as_uri(),
        )

        train = pd.DataFrame([
            {
                **SMOKE_INPUT,
                "AT": 10.0 + i,
                "CO": 1.0 + i * 0.2,
                "NOX": 50.0,
                "year": 2011,
                "source_row": i,
            }
            for i in range(10)
        ])

        evaluation = train.assign(
            year=2015,
            AT=train["AT"] + 0.1,
        )

        result = track_training(
            train,
            evaluation,
            dataset_version="synthetic",
            git_sha="local-test",
            dvc_hash="synthetic",
            eval_dvc_hash="synthetic",
            experiment_name=experiment_name,
        )

        print("\nTRACKING RESULTS")
        print(result)

        client = MlflowClient()
        run = client.get_run(result["run_id"])

        print("\nLOGGED PARAMETERS")
        print(run.data.params)

        print("\nLOGGED METRICS")
        print(run.data.metrics)

        if run.info.status != "FINISHED":
            raise RuntimeError("MLflow run did not finish.")

        if not result["approved"]:
            raise RuntimeError("Synthetic baseline rejected.")

        model = mlflow.sklearn.load_model(
            result["model_uri"]
        )

        predictions = predict_co(
            model,
            evaluation.head(3),
        )

        print("\nRELOADED MODEL PREDICTIONS")
        print(predictions)

        # Register the approved test model.
        first = mlflow.register_model(
            result["model_uri"],
            model_name,
        )

        client.set_model_version_tag(
            model_name,
            first.version,
            "approval_status",
            "approved",
        )

        # Assign the champion alias.
        client.set_registered_model_alias(
            model_name,
            "champion",
            first.version,
        )

        print("\nINITIAL CHAMPION:", first.version)

        # Create a newer test version.
        second = mlflow.register_model(
            result["model_uri"],
            model_name,
        )

        client.set_model_version_tag(
            model_name,
            second.version,
            "approval_status",
            "unapproved",
        )

        print("NEWER VERSION:", second.version)

        # Confirm champion did not automatically change.
        champion = client.get_model_version_by_alias(
            model_name,
            "champion",
        )

        print("RESOLVED CHAMPION:", champion.version)

        if champion.version != first.version:
            raise RuntimeError("Incorrect champion version.")

        # Retrieve the exact approved version.
        loaded = mlflow.sklearn.load_model(
            f"models:/{model_name}/{champion.version}"
        )

        champion_predictions = predict_co(
            loaded,
            evaluation.head(3),
        )

        np.testing.assert_allclose(
            predictions,
            champion_predictions,
        )

        print("CHAMPION PREDICTIONS:", champion_predictions)

        print("\nMLflow tracking and registry smoke test PASSED.")


if __name__ == "__main__":
    main()