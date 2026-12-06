"""Reusable model training functions for EmissionLens."""

import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from common.config import FEATURES, TARGET, YEAR_COL
from common.contract import validate_frame
from ml.data import EVAL_YEAR, VERSIONS
from ml.evaluate import calculate_metrics, predict_co
from ml.provenance import REVISION_DIR, verify_revision_file

POLICY_PATH = Path(__file__).with_name("quality_gates.json")


def load_policy():
    """Load the frozen model configuration."""

    with POLICY_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def load_release(version):
    """Load and validate the selected training and evaluation datasets."""

    if version not in VERSIONS:
        raise ValueError(f"Unsupported dataset version: {version}")

    train_path = REVISION_DIR / f"{version}.csv"
    eval_path = REVISION_DIR / f"eval_{EVAL_YEAR}.csv"

    verify_revision_file(train_path)
    verify_revision_file(eval_path)

    train = pd.read_csv(train_path)
    evaluation = pd.read_csv(eval_path)

    for name, frame in [("training", train), ("evaluation", evaluation)]:
        errors = validate_frame(frame)["errors"]

        if errors:
            raise ValueError(f"Invalid {name} dataset: {errors}")

        if frame.duplicated(subset=[YEAR_COL, "source_row"]).any():
            raise ValueError(f"Duplicate source identities in {name} data.")

    if set(train[YEAR_COL]) != set(VERSIONS[version]):
        raise ValueError("Incorrect training years.")

    if set(evaluation[YEAR_COL]) != {EVAL_YEAR}:
        raise ValueError("Incorrect evaluation year.")

    train_ids = set(zip(train[YEAR_COL], train["source_row"], strict=True))
    eval_ids = set(zip(evaluation[YEAR_COL], evaluation["source_row"], strict=True))

    if train_ids & eval_ids:
        raise ValueError("Training and evaluation datasets overlap.")

    return train, evaluation


def fit_model(train, policy):
    """Train the configured model using training data only."""

    errors = validate_frame(train)["errors"]

    if errors:
        raise ValueError(f"Invalid training data: {errors}")

    if policy["model"]["name"] != "ExtraTreesRegressor":
        raise ValueError("Unsupported model configuration.")

    model = ExtraTreesRegressor(**policy["model"]["params"])

    x_train = train[FEATURES]
    y_train = train[TARGET]

    model.fit(x_train, y_train)

    return model


def evaluate_model(model, evaluation):
    """Evaluate a trained model using the shared metric policy."""

    predictions = predict_co(model, evaluation)

    return calculate_metrics(evaluation[TARGET], predictions)