"""Generate CO predictions using the loaded model and validated inputs."""

# predict_co(): Prepares the user inputs, runs the loaded model,
# checks the prediction and returns the result.

import math

import pandas as pd

from app.schemas import PredictionInput
from common.config import FEATURES


def predict_co(model, sample: PredictionInput, version: str):
    # Arrange the measurements in the expected feature order.
    input_data = pd.DataFrame(
        [sample.model_dump()], columns=FEATURES #Ensures the nine features are in the correct order.
    ) # sample.model_dump: Converts validated user inputs into a dictionary.

    # Generate the CO prediction.
    prediction = float(model.predict(input_data)[0])

    # Reject invalid numerical predictions.
    if not math.isfinite(prediction):
        raise ValueError("Model returned an invalid prediction")

    # Prevent negative CO predictions.
    prediction = max(0.0, prediction)

    # Return the prediction, unit and loaded model version.
    return {
        "co_mg_m3": prediction,
        "unit": "mg/m³",
        "model_version": version,
    }
