"""Continuous training candidate preparation and evaluation."""

from common.config import TARGET
from ml.evaluate import calculate_metrics, predict_co
from ml.provenance import REVISION_DIR
from ml.registry import MODEL_NAME, load_champion, resolve_champion
from ml.retraining import decide_retraining
from ml.tracking import track_training
from ml.train import load_release
from ml.train_baseline import get_dvc_hash


def prepare_candidate(
    client,
    dataset_version,
    *,
    git_sha,
    model_name=MODEL_NAME,
    experiment_name="EmissionLens-CO",
):
    """Validate data, evaluate champion and train when required.

    This function never changes the champion alias.
    """

    if dataset_version not in {"v1", "v2"}:
        raise ValueError("Unsupported dataset version")

    # 1. Validate the selected dataset release.
    train_path = REVISION_DIR / f"{dataset_version}.csv"
    eval_path = REVISION_DIR / "eval_2015.csv"

    dataset_hash = get_dvc_hash(train_path)
    eval_hash = get_dvc_hash(eval_path)

    train, evaluation = load_release(dataset_version)

    # 2. Resolve and load the current approved champion.
    champion, model = load_champion(client, model_name)

    champion_version = str(champion.version)
    champion_run = client.get_run(champion.run_id)

    if champion_run.info.status != "FINISHED":
        raise RuntimeError("Champion source run is not finished")

    champion_params = champion_run.data.params

    if champion_params.get("eval_dvc_hash") != eval_hash:
        raise RuntimeError("Champion evaluation dataset hash mismatch")

    if champion_params.get("dataset_version") != champion.tags.get(
        "dataset_version"
    ):
        raise RuntimeError("Champion dataset lineage mismatch")

    champion_dataset_hash = champion_params.get("dvc_hash")

    # 3. Evaluate the champion on the locked evaluation dataset.
    champion_predictions = predict_co(model, evaluation)

    champion_metrics = calculate_metrics(
        evaluation[TARGET],
        champion_predictions,
    )

    # 4. Apply the retraining trigger policy.
    retraining = decide_retraining(
        dataset_hash=dataset_hash,
        champion_dataset_hash=champion_dataset_hash,
        champion_rmse=champion_metrics["rmse"],
    )

    result = {
        "dataset_version": dataset_version,
        "git_sha": git_sha,
        "dvc_hash": dataset_hash,
        "eval_dvc_hash": eval_hash,
        "validation": "passed",
        "champion_before": champion_version,
        "champion_after": champion_version,
        "champion_run_id": champion.run_id,
        "champion_metrics": champion_metrics,
        "retrained": retraining.required,
        "retraining_reason": retraining.reason,
        "candidate": None,
        "decision": "champion_retained",
    }

    # 5. Train a candidate only when required.
    if retraining.required:
        candidate = track_training(
            train,
            evaluation,
            dataset_version=dataset_version,
            git_sha=git_sha,
            dvc_hash=dataset_hash,
            eval_dvc_hash=eval_hash,
            champion_rmse=champion_metrics["rmse"],
            experiment_name=experiment_name,
        )

        result["candidate"] = candidate

        if candidate["approved"]:
            result["decision"] = "candidate_eligible"
        else:
            result["decision"] = "candidate_rejected"

        client.set_tag(
            candidate["run_id"],
            "champion_before",
            champion_version,
        )

        client.set_tag(
            candidate["run_id"],
            "retraining_reason",
            retraining.reason,
        )

        client.set_tag(
            candidate["run_id"],
            "ct_decision",
            result["decision"],
        )

    # 6. Confirm the champion has not changed during evaluation.
    current = resolve_champion(client, model_name)

    if str(current.version) != champion_version:
        raise RuntimeError("Champion changed during CT evaluation")

    return result