"""Training reference profiles and feature drift detection."""

import numpy as np

from common.config import FEATURES

PROFILE_SCHEMA_VERSION = 1
DRIFT_THRESHOLD = 0.20
REFERENCE_BINS = 10


def _feature_values(frame, feature):
    """Extract finite numeric observations for one feature."""

    if feature not in frame.columns:
        raise ValueError(f"Missing feature: {feature}")

    values = frame[feature].to_numpy(dtype=float)

    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"Empty or invalid feature: {feature}")

    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite values in feature: {feature}")

    return values


def _distribution(values, minimum, maximum, cuts):
    """Calculate probabilities using fixed reference bins."""

    indices = np.searchsorted(
        cuts,
        values,
        side="right",
    ) + 1

    # Preserve observations outside the training range.
    indices[values < minimum] = 0
    indices[values > maximum] = len(cuts) + 2

    counts = np.bincount(
        indices,
        minlength=len(cuts) + 3,
    )

    return counts / values.size


def build_reference_profile(
    training,
    *,
    dataset_version,
    dvc_hash,
):
    """Build a JSON-compatible profile from training inputs only."""

    if dataset_version not in {"v1", "v2"}:
        raise ValueError("Unsupported dataset version")

    if not isinstance(dvc_hash, str) or not dvc_hash.strip():
        raise ValueError("Training DVC hash is required")

    profile = {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "dataset_version": dataset_version,
        "dvc_hash": dvc_hash,
        "training_rows": len(training),
        "feature_order": list(FEATURES),
        "threshold": DRIFT_THRESHOLD,
        "features": {},
    }

    for feature in FEATURES:
        values = _feature_values(training, feature)

        minimum = float(values.min())
        maximum = float(values.max())

        quantiles = np.linspace(
            0,
            1,
            REFERENCE_BINS + 1,
        )[1:-1]

        cuts = np.unique(
            np.quantile(values, quantiles)
        )

        cuts = cuts[
            (cuts > minimum) & (cuts < maximum)
        ]

        probabilities = _distribution(
            values,
            minimum,
            maximum,
            cuts,
        )

        profile["features"][feature] = {
            "minimum": minimum,
            "maximum": maximum,
            "cuts": cuts.tolist(),
            "probabilities": probabilities.tolist(),
        }

    return profile


def _validate_feature_profile(reference):
    """Reject malformed reference distributions."""

    minimum = float(reference["minimum"])
    maximum = float(reference["maximum"])

    cuts = np.asarray(
        reference["cuts"],
        dtype=float,
    )

    probabilities = np.asarray(
        reference["probabilities"],
        dtype=float,
    )

    if not np.isfinite([minimum, maximum]).all():
        raise ValueError("Invalid reference bounds")

    if minimum > maximum:
        raise ValueError("Invalid reference bounds")

    if cuts.ndim != 1 or not np.isfinite(cuts).all():
        raise ValueError("Invalid reference cuts")

    if (
        np.any(cuts <= minimum)
        or np.any(cuts >= maximum)
        or np.any(np.diff(cuts) <= 0)
    ):
        raise ValueError("Invalid reference cuts")

    if probabilities.shape != (len(cuts) + 3,):
        raise ValueError("Invalid reference probabilities")

    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or not np.isclose(
            probabilities.sum(),
            1.0,
            rtol=0,
            atol=1e-12,
        )
    ):
        raise ValueError("Invalid reference probabilities")

    return minimum, maximum, cuts, probabilities

def build_model_reference_profile(
    training,
    *,
    dataset_version,
    dvc_hash,
    source_run_id,
    training_git_sha,
    profile_git_sha,
):
    """Build a training profile with explicit model-run lineage."""

    identities = {
        "source_run_id": source_run_id,
        "training_git_sha": training_git_sha,
        "profile_git_sha": profile_git_sha,
    }

    for key, value in identities.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing profile identity: {key}")

    profile = build_reference_profile(
        training,
        dataset_version=dataset_version,
        dvc_hash=dvc_hash,
    )

    profile.update(identities)

    return profile
def calculate_drift(reference_profile, observations):
    """Compare recent observations with fixed training distributions."""

    validated = validate_reference_profile(
        reference_profile
    )

    results = {}

    for feature in FEATURES:
        values = _feature_values(
            observations,
            feature,
        )

        minimum, maximum, cuts, expected = (
            validated[feature]
        )

        observed = _distribution(
            values,
            minimum,
            maximum,
            cuts,
        )

        score = float(
            0.5 * np.abs(expected - observed).sum()
        )

        score = float(np.clip(score, 0, 1))

        flagged = bool(
            score >= DRIFT_THRESHOLD
            or np.isclose(
                score,
                DRIFT_THRESHOLD,
                rtol=0,
                atol=1e-12,
            )
        )

        results[feature] = {
            "total_variation": score,
            "flagged": flagged,
        }

    return results
def validate_reference_profile(reference_profile):
    """Validate the complete reference profile structure."""

    if (
        reference_profile.get("schema_version")
        != PROFILE_SCHEMA_VERSION
    ):
        raise ValueError("Unsupported profile schema")

    if reference_profile.get("feature_order") != list(FEATURES):
        raise ValueError("Reference feature order mismatch")

    if reference_profile.get("threshold") != DRIFT_THRESHOLD:
        raise ValueError("Reference threshold mismatch")

    references = reference_profile.get("features")

    if (
        not isinstance(references, dict)
        or set(references) != set(FEATURES)
    ):
        raise ValueError("Reference features mismatch")

    return {
        feature: _validate_feature_profile(
            references[feature]
        )
        for feature in FEATURES
    }