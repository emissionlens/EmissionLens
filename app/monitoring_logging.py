"""Optional structured application logging and request tracing."""

import logging
import os
import re
import sys
import uuid
from time import perf_counter

from starlette.datastructures import Headers, MutableHeaders


# Enable bonus monitoring only when explicitly requested.
def monitoring_enabled():
    return os.getenv("MONITORING_ENABLED", "").lower() in {
        "1", "true", "yes"
    }


def create_structured_logger(level="INFO"):
    """Initialize JSON logging without requiring optional dependencies."""

    try:
        import structlog

        numeric_level = getattr(
            logging, level.upper(), logging.INFO
        )

        if not isinstance(numeric_level, int):
            numeric_level = logging.INFO

        return structlog.wrap_logger(
            structlog.PrintLoggerFactory(file=sys.stdout)(),
            processors=[
                structlog.processors.add_log_level,
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.JSONRenderer(),
            ],
            wrapper_class=structlog.make_filtering_bound_logger(
                numeric_level
            ),
            context_class=dict,
            cache_logger_on_first_use=True,
        )

    except Exception:
        logging.getLogger(__name__).warning(
            "Optional structured logging unavailable"
        )
        return None


def safe_event(logger, event, *, failed=False, **fields):
    """Record an event without interrupting application behavior."""

    if logger is None:
        return

    try:
        if failed:
            logger.error(event, **fields)
        else:
            logger.info(event, **fields)
    except Exception:
        return


def request_identity(value):
    """Accept bounded request identifiers or generate a new one."""

    if value and re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", value
    ):
        return value

    return uuid.uuid4().hex


class RequestLoggingMiddleware:
    """Trace HTTP requests without changing prediction responses."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        service = scope.get("app")
        logger = getattr(
            getattr(service, "state", None),
            "structured_logger",
            None,
        )

        metrics = getattr(
            getattr(service, "state", None),
            "metrics",
            None,
        )

        if scope["type"] != "http" or (
            logger is None and metrics is None
        ):
            await self.app(scope, receive, send)
            return

        request_id = request_identity(
            Headers(scope=scope).get("X-Request-ID")
        )

        scope.setdefault("state", {})[
            "monitoring_request_id"
        ] = request_id

        started = perf_counter()
        status = 500

        async def traced_send(message):
            nonlocal status

            if message["type"] == "http.response.start":
                status = message["status"]

                MutableHeaders(scope=message)[
                    "X-Request-ID"
                ] = request_id

            await send(message)

        try:
            await self.app(scope, receive, traced_send)

        finally:
            # Use the registered route, not arbitrary URLs or queries.
            route = getattr(
                scope.get("route"), "path", "<unmatched>"
            )

            method = scope["method"]

            if method not in {
                "GET", "POST", "PUT", "PATCH", "DELETE",
                "HEAD", "OPTIONS"
            }:
                method = "OTHER"

            duration = perf_counter() - started

            if metrics is not None:
                try:
                    metrics.record_request(
                        method, route, status, duration
                    )
                except Exception:
                    safe_event(
                        logger,
                        "request_metrics_failed",
                        failed=True,
                        request_id=request_id,
                    )

            safe_event(
                logger,
                "request_completed",
                failed=status >= 400,
                request_id=request_id,
                method=method,
                path=route,
                status=status,
                duration_ms=round(
                    duration * 1000, 3
                ),
            )
