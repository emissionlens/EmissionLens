"""MLflow experiment tracking for EmissionLens."""

from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature

from common.config import FEATURES, TARGET
from ml.drift import build_model_reference_profile
from ml.evaluate import calculate_metrics, predict_co
from ml.promotion import decide_promotion
from ml.train import fit_model, load_policy


def track_training(
    train,
    evaluation,
    *,
    dataset_version,
    git_sha,
    dvc_hash,
    eval_dvc_hash,
    champion_rmse=None,
    experiment_name="EmissionLens-CO",
):
    """Train, evaluate and log a model without changing the registry."""

    policy = load_policy()

    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(
        run_name=f"training-{dataset_version}"
    ) as run:

        # 1. Record dataset and code identity.
        mlflow.log_params({
            "dataset_version": dataset_version,
            "git_sha": git_sha,
            "dvc_hash": dvc_hash,
            "eval_dvc_hash": eval_dvc_hash,
            "model_name": policy["model"]["name"],
            "training_rows": len(train),
            "evaluation_rows": len(evaluation),
            "rmse_ceiling": policy["rmse_ceiling"],
            "min_improvement_pct": policy[
                "min_relative_improvement_pct"
            ],
            "prediction_policy": policy["prediction_policy"],
        })

        mlflow.log_params(policy["model"]["params"])

        # 2. Generate the model-linked monitoring reference profile.
        # Use training observations only to prevent evaluation leakage.
        reference_profile = build_model_reference_profile(
            train,
            dataset_version=dataset_version,
            dvc_hash=dvc_hash,
            source_run_id=run.info.run_id,
            training_git_sha=git_sha,
            profile_git_sha=git_sha,
        )

        mlflow.log_dict(
            reference_profile,
            "reference_profile.json",
        )

        # 3. Train the model.
        start = perf_counter()

        model = fit_model(train, policy)

        training_time = perf_counter() - start

        # 4. Evaluate the model.
        predictions = predict_co(model, evaluation)

        metrics = calculate_metrics(
            evaluation[TARGET],
            predictions,
        )

        mlflow.log_metrics(metrics)
        mlflow.log_metric(
            "training_time_seconds",
            training_time,
        )

        # 5. Apply quality gates.
        decision = decide_promotion(
            metrics["rmse"],
            champion_rmse,
        )

        mlflow.set_tags({
            "quality_gate_passed": str(decision.approved).lower(),
            "decision_reason": decision.reason,
        })

        if champion_rmse is not None:
            mlflow.log_metric("champion_rmse", champion_rmse)

        if decision.improvement_pct is not None:
            mlflow.log_metric(
                "improvement_pct",
                decision.improvement_pct,
            )

        # 6. Save evaluation artifacts.
        results = pd.DataFrame({
            "actual_co": evaluation[TARGET].to_numpy(),
            "predicted_co": predictions,
        })

        results["residual"] = (
            results["actual_co"] - results["predicted_co"]
        )

        mlflow.log_dict(metrics, "evaluation/metrics.json")
        mlflow.log_dict(policy, "quality_gates.json")

        with TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            results.to_csv(path, index=False)

            mlflow.log_artifact(
                str(path),
                artifact_path="evaluation",
            )

        # 7. Define the model's input/output contract.
        input_example = (
            train[FEATURES]
            .head(5)
            .astype(float)
        )

        signature = infer_signature(
            input_example,
            predict_co(model, input_example),
        )

        dependencies = [
            f"{package}=={version(package)}"
            for package in [
                "mlflow",
                "scikit-learn",
                "numpy",
                "pandas",
                "scipy",
                "cloudpickle",
            ]
        ]

        # 8. Save the trained model.
        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            input_example=input_example,
            serialization_format="cloudpickle",
            pip_requirements=dependencies,
        )

        mlflow.set_tag("model_uri", model_info.model_uri)

        return {
            "run_id": run.info.run_id,
            "model_uri": model_info.model_uri,
            "metrics": metrics,
            "approved": decision.approved,
            "reason": decision.reason,
        }