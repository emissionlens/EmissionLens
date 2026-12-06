
"""Load and validate the synthetic or approved champion model at startup."""

# load_test_model(): Loads Person A's local synthetic model.
# load_champion_model(): Reuses Person B's registry implementation
# to resolve, validate and load the approved champion.
# load_model(): Selects the environment-specific model and
# verifies that it can generate a valid prediction.

import json
import math
import os
from pathlib import Path

import joblib
import pandas as pd

from common.config import FEATURES, SMOKE_INPUT


def load_test_model():
    directory = Path(os.environ["LOCAL_MODEL_DIR"])

    metadata = json.loads(
        (directory / "model-meta.json").read_text(encoding="utf-8")
    )

    version = metadata["version"]

    if (
        metadata.get("dataset_version") != "synthetic"
        or not isinstance(version, str)
        or not version
    ):
        raise ValueError("Invalid synthetic model metadata")

    model = joblib.load(directory / "model.joblib")

    return model, version, "synthetic"


def load_champion_model():
    import mlflow
    from mlflow import MlflowClient

    from ml.registry import MODEL_NAME, load_champion

    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    mlflow.set_tracking_uri(tracking_uri)

    registry_uri = os.getenv("MLFLOW_REGISTRY_URI") or tracking_uri
    mlflow.set_registry_uri(registry_uri)

    model_name = os.getenv("MODEL_NAME", MODEL_NAME)

    client = MlflowClient()

    champion, model = load_champion(
        client,
        model_name=model_name,
    )

    return model, str(champion.version), "mlflow"


def load_model():
    environment = os.getenv("APP_ENV")

    if environment == "test":
        model, version, source = load_test_model()

    elif environment == "production":
        model, version, source = load_champion_model()

    else:
        raise ValueError("APP_ENV must be test or production")

    sample = pd.DataFrame([SMOKE_INPUT], columns=FEATURES)
    prediction = float(model.predict(sample)[0])

    if not math.isfinite(prediction):
        raise ValueError("Model returned an invalid prediction")

    return model, version, source
