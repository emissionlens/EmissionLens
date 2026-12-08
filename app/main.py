"""Main FastAPI backend serving the frontend, managing the model,
validating inputs and handling prediction requests."""

# lifespan(): Loads and checks the model when the application starts.
# home(): Reads and validates the sample measurements and passes them to the HTML template
# get_loaded_model(): Checks whether a usable model is available.
# health(): Checks whether the application is running.
# ready(): Checks whether the application is ready to make predictions.
# model_info(): Returns the loaded model's source and version.
# predict(): Receives validated inputs and returns the CO prediction.
# validation_exception_handler(): Returns JSON-safe validation errors.

import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.logging_conf import configure_logging
from app.model_loader import load_model
from app.monitoring_drift import start_drift_monitor
from app.monitoring_logging import (
    RequestLoggingMiddleware,
    create_structured_logger,
    monitoring_enabled,
    safe_event,
)
from app.monitoring_metrics import create_metrics
from app.predictor import predict_co
from app.schemas import PredictionInput

log = logging.getLogger(__name__)


# Locate frontend files and sample measurements.
BASE_DIR = Path(__file__).resolve().parent
SAMPLE_PATH = BASE_DIR.parent / "samples" / "valid_input.json"


@asynccontextmanager
async def lifespan(service: FastAPI):
    level = os.getenv("LOG_LEVEL", "INFO")
    configure_logging(level)

    # Optional structured logging must not affect model availability.
    service.state.structured_logger = (
        create_structured_logger(level)
        if monitoring_enabled()
        else None
    )
    structured_logger = service.state.structured_logger
    service.state.loaded_model = None
    service.state.drift_monitor = None
    service.state.metrics = None

    # Load the appropriate model when the application starts.
    try:
        service.state.loaded_model = load_model()
    except Exception:
        if structured_logger is None:
            log.exception("Could not load the model")
        else:
            safe_event(
                structured_logger,
                "model_loading_failed",
                failed=True,
            )
    else:
        _, version, source = service.state.loaded_model
        if structured_logger is None:
            log.info(
                "Loaded model version %s from %s", version, source
            )
        else:
            safe_event(
                structured_logger,
                "model_loaded",
                model_version=version,
                source=source,
            )

        # Initialize monitoring separately from model readiness.
        if monitoring_enabled():
            service.state.drift_monitor = start_drift_monitor(
                version, source, structured_logger
            )

    # Metrics remain independent of model readiness.
    if monitoring_enabled():
        loaded = service.state.loaded_model

        service.state.metrics = create_metrics(
            loaded[1] if loaded is not None else None,
            service.state.drift_monitor,
        )

    yield


app = FastAPI(
    title="EmissionLens AI",
    lifespan=lifespan,
)



# Request tracing is inactive when monitoring is disabled.
app.add_middleware(RequestLoggingMiddleware)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
):
    errors = [
        {
            "loc": error["loc"],
            "msg": error["msg"],
            "type": error["type"],
        }
        for error in exc.errors()
    ]

    return JSONResponse(
        status_code=422,
        content={"detail": errors},
    )


# Make CSS and JavaScript files available to the browser.
app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static",
)

# Configure the HTML template directory.
templates = Jinja2Templates(
    directory=BASE_DIR / "templates"
)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    sample = PredictionInput.model_validate_json(
        SAMPLE_PATH.read_text(encoding="utf-8")
    )

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"sample_input": sample.model_dump()},
    )


def get_loaded_model():
    if app.state.loaded_model is None:
        raise HTTPException(503, "Model unavailable")

    return app.state.loaded_model


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    _, version, _ = get_loaded_model()

    return {
        "status": "ready",
        "model_version": version,
    }


@app.get("/model-info")
def model_info():
    _, version, source = get_loaded_model()

    return {
        "source": source,
        "model_version": version,
    }


@app.get("/metrics", include_in_schema=False)
def metrics_endpoint():
    """Expose optional Prometheus metrics for local monitoring."""

    if not monitoring_enabled():
        raise HTTPException(404, "Monitoring disabled")

    metrics = getattr(app.state, "metrics", None)

    if metrics is None:
        raise HTTPException(503, "Metrics unavailable")

    try:
        payload, content_type = metrics.render()
    except Exception:
        raise HTTPException(
            503, "Metrics unavailable"
        ) from None

    return Response(
        content=payload,
        headers={"Content-Type": content_type},
    )


@app.post("/predict")
def predict(sample: PredictionInput, request: Request):
    model, version, _ = get_loaded_model()

    structured_logger = getattr(
        request.app.state, "structured_logger", None
    )

    request_id = getattr(
        request.state, "monitoring_request_id", None
    )

    started = perf_counter()

    try:
        result = predict_co(model, sample, version)
    except Exception:
        if structured_logger is None:
            log.exception("Prediction failed")
        else:
            safe_event(
                structured_logger,
                "prediction_failed",
                failed=True,
                request_id=request_id,
                model_version=version,
                latency_ms=round(
                    (perf_counter() - started) * 1000, 3
                ),
            )
        raise HTTPException(500, "Prediction failed") from None

    prediction_id = uuid.uuid4().hex

    # Observe validated inputs only after successful inference.
    drift_monitor = getattr(
        request.app.state, "drift_monitor", None
    )

    if drift_monitor is not None:
        try:
            drift_monitor.observe(
                sample.model_dump(),
                model_version=version,
            )
        except Exception:
            safe_event(
                structured_logger,
                "drift_observation_failed",
                failed=True,
                model_version=version,
            )

    # Record successful predictions without affecting inference.
    metrics = getattr(request.app.state, "metrics", None)

    if metrics is not None:
        try:
            metrics.record_prediction(
                version, result["co_mg_m3"]
            )
        except Exception:
            safe_event(
                structured_logger,
                "prediction_metrics_failed",
                failed=True,
                request_id=request_id,
            )

    # Log the prediction without exposing its original input row.
    safe_event(
        structured_logger,
        "prediction_made",
        request_id=request_id,
        prediction_id=prediction_id,
        model_version=version,
        co_mg_m3=result["co_mg_m3"],
        latency_ms=round(
            (perf_counter() - started) * 1000, 3
        ),
        number_of_features=len(sample.model_dump()),
        number_of_missing_values=0,
    )

    return {
        "prediction_id": prediction_id,
        **result,
    }
