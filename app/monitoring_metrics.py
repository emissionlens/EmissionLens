"""Optional Prometheus metrics for application and model monitoring."""

import logging

from common.config import FEATURES


class DriftCollector:
    """Expose current drift measurements without retaining stale scores."""

    def __init__(self, monitor):
        self.monitor = monitor

    def collect(self):
        from prometheus_client.core import GaugeMetricFamily

        ready = GaugeMetricFamily(
            "drift_ready",
            "Whether feature drift measurements are available",
        )

        window = GaugeMetricFamily(
            "drift_window_count",
            "Number of observations in the drift window",
        )

        scores = GaugeMetricFamily(
            "feature_drift",
            "Feature total variation distance",
            labels=["feature", "model_version"],
        )

        snapshot = None

        if self.monitor is not None:
            try:
                snapshot = self.monitor.snapshot()
            except Exception:
                snapshot = None

        available = bool(
            snapshot and snapshot["ready"]
        )

        ready.add_metric([], int(available))

        window.add_metric(
            [],
            snapshot["window_count"] if snapshot else 0,
        )

        if available:
            for feature in FEATURES:
                scores.add_metric(
                    [feature, snapshot["model_version"]],
                    snapshot["features"][feature]["total_variation"],
                )

        yield ready
        yield window
        yield scores


class ApplicationMetrics:
    """Maintain independent metrics for one application activation."""

    def __init__(self, version, drift_monitor):
        from prometheus_client import (
            CollectorRegistry,
            Counter,
            Gauge,
            Histogram,
        )

        self.registry = CollectorRegistry()

        self.requests = Counter(
            "http_requests_total",
            "Completed HTTP requests",
            ["method", "path", "status"],
            registry=self.registry,
        )

        self.duration = Histogram(
            "http_request_duration_seconds",
            "HTTP request duration in seconds",
            ["path"],
            registry=self.registry,
        )

        self.predictions = Counter(
            "predictions_total",
            "Successful CO predictions",
            ["model_version"],
            registry=self.registry,
        )

        self.co = Histogram(
            "co_prediction_mg_m3",
            "Predicted CO concentration in mg/m3",
            ["model_version"],
            buckets=(0, 0.5, 1, 2, 3, 5, 10, 20, 50, 100),
            registry=self.registry,
        )

        self.model_info = Gauge(
            "model_info",
            "Currently loaded model version",
            ["model_version"],
            registry=self.registry,
        )

        if version is not None:
            self.model_info.labels(
                model_version=str(version)
            ).set(1)

        self.registry.register(
            DriftCollector(drift_monitor)
        )

    def record_request(self, method, path, status, duration):
        """Record request statistics using bounded labels."""

        self.requests.labels(
            method=method,
            path=path,
            status=str(status),
        ).inc()

        self.duration.labels(
            path=path
        ).observe(duration)

    def record_prediction(self, version, co):
        """Record a successful model prediction."""

        self.predictions.labels(
            model_version=str(version)
        ).inc()

        self.co.labels(
            model_version=str(version)
        ).observe(co)

    def render(self):
        """Return the current Prometheus exposition."""

        from prometheus_client import (
            CONTENT_TYPE_LATEST,
            generate_latest,
        )

        return (
            generate_latest(self.registry),
            CONTENT_TYPE_LATEST,
        )


def create_metrics(version, drift_monitor):
    """Initialize optional metrics without blocking application startup."""

    try:
        return ApplicationMetrics(version, drift_monitor)

    except Exception:
        logging.getLogger(__name__).warning(
            "Optional Prometheus metrics unavailable"
        )
        return None
