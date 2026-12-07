"""Connect the loaded model to optional feature drift monitoring."""

from threading import Lock, Thread

from app.monitoring_logging import safe_event


def load_model_profile(version):
    """Retrieve the profile for the concrete loaded model version."""

    import os

    from mlflow import MlflowClient

    from ml.drift_loader import load_reference_profile
    from ml.registry import MODEL_NAME

    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    registry_uri = (
        os.getenv("MLFLOW_REGISTRY_URI") or tracking_uri
    )

    client = MlflowClient(
        tracking_uri=tracking_uri,
        registry_uri=registry_uri,
    )

    model_name = os.getenv("MODEL_NAME", MODEL_NAME)

    registered_version = client.get_model_version(
        model_name, version
    )

    if str(registered_version.version) != str(version):
        raise RuntimeError("Monitoring model version mismatch")

    return load_reference_profile(
        client, registered_version
    )


class ApplicationDrift:
    """Manage an optional drift monitor for one model activation."""

    def __init__(self, version, logger=None):
        self.model_version = str(version)
        self._logger = logger
        self._monitor = None
        self._lock = Lock()

    def initialize(self):
        """Load monitoring artifacts independently of model readiness."""

        try:
            from ml.drift_monitor import DriftMonitor

            profile = load_model_profile(
                self.model_version
            )

            monitor = DriftMonitor(
                self.model_version, profile
            )

            with self._lock:
                self._monitor = monitor

            safe_event(
                self._logger,
                "drift_monitor_initialized",
                model_version=self.model_version,
            )

        except Exception:
            safe_event(
                self._logger,
                "drift_monitor_unavailable",
                failed=True,
                model_version=self.model_version,
            )

    def observe(self, features, *, model_version):
        """Record only successful predictions from this activation."""

        with self._lock:
            if self._monitor is None:
                return

            try:
                self._monitor.observe(
                    features,
                    model_version=model_version,
                )

            except Exception:
                self._monitor = None

                safe_event(
                    self._logger,
                    "drift_monitor_failed",
                    failed=True,
                    model_version=self.model_version,
                )

    def snapshot(self):
        """Return available drift state without inventing scores."""

        with self._lock:
            if self._monitor is None:
                return None

            return self._monitor.snapshot()


def start_drift_monitor(version, source, logger=None):
    """Start optional monitoring without delaying application readiness."""

    if source != "mlflow":
        return None

    try:
        state = ApplicationDrift(version, logger)

        worker = Thread(
            target=state.initialize,
            name="emissionlens-drift-loader",
            daemon=True,
        )

        worker.start()

        return state

    except Exception:
        safe_event(
            logger,
            "drift_monitor_start_failed",
            failed=True,
            model_version=version,
        )

        return None
