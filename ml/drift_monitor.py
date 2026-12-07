"""Thread-safe rolling-window feature drift monitoring."""

from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from math import isfinite
from numbers import Real
from threading import Lock

import pandas as pd

from common.config import FEATURES
from ml.drift import calculate_drift, validate_reference_profile

WINDOW_SIZE = 500
UPDATE_INTERVAL = 100


class DriftMonitor:
    """Maintain a bounded observation window for one model activation."""

    def __init__(
        self,
        model_version,
        reference_profile,
    ):
        version = str(model_version)

        if (
            not version.isascii()
            or not version.isdigit()
            or int(version) < 1
        ):
            raise ValueError("Invalid model version")

        profile = deepcopy(reference_profile)

        validate_reference_profile(profile)

        self._model_version = version
        self._profile = profile

        self._window = deque(maxlen=WINDOW_SIZE)
        self._lock = Lock()

        self._observations_seen = 0
        self._last_calculated_at = None
        self._scores = None

    @property
    def model_version(self):
        """Return the concrete monitored model version."""

        return self._model_version

    def _validate_observation(self, features):
        """Extract finite numeric input features only."""

        if not isinstance(features, Mapping):
            raise ValueError("Invalid observation")

        observation = {}

        for feature in FEATURES:
            if feature not in features:
                raise ValueError(
                    f"Missing feature: {feature}"
                )

            value = features[feature]

            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(value)
            ):
                raise ValueError(
                    f"Invalid feature value: {feature}"
                )

            observation[feature] = float(value)

        return observation

    def _snapshot_unlocked(self):
        """Return monitoring state while holding the lock."""

        return {
            "model_version": self._model_version,
            "observations_seen": self._observations_seen,
            "window_count": len(self._window),
            "window_capacity": WINDOW_SIZE,
            "update_interval": UPDATE_INTERVAL,
            "last_calculated_at": self._last_calculated_at,
            "ready": self._scores is not None,
            "features": deepcopy(self._scores),
        }

    def snapshot(self):
        """Return an independent copy of current monitoring state."""

        with self._lock:
            return self._snapshot_unlocked()

    def observe(
        self,
        features,
        *,
        model_version,
    ):
        """Record a successful prediction's input observations.

        Return a new monitoring snapshot when drift is recalculated.
        Otherwise return None.
        """

        if str(model_version) != self._model_version:
            raise ValueError(
                "Observation model version mismatch"
            )

        observation = self._validate_observation(
            features
        )

        with self._lock:
            self._window.append(observation)
            self._observations_seen += 1

            if len(self._window) < WINDOW_SIZE:
                return None

            if (
                self._observations_seen
                % UPDATE_INTERVAL
                != 0
            ):
                return None

            frame = pd.DataFrame(
                list(self._window),
                columns=FEATURES,
            )

            self._scores = calculate_drift(
                self._profile,
                frame,
            )

            self._last_calculated_at = (
                self._observations_seen
            )

            return self._snapshot_unlocked()