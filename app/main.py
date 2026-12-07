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

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.logging_conf import configure_logging
from app.model_loader import load_model
from app.predictor import predict_co
from app.schemas import PredictionInput

log = logging.getLogger(__name__)


# Locate frontend files and sample measurements.
BASE_DIR = Path(__file__).resolve().parent
SAMPLE_PATH = BASE_DIR.parent / "samples" / "valid_input.json"


@asynccontextmanager
async def lifespan(service: FastAPI):
    configure_logging(os.getenv("LOG_LEVEL", "INFO"))
    service.state.loaded_model = None

    # Load the appropriate model when the application starts.
    try:
        service.state.loaded_model = load_model()
    except Exception:
        log.exception("Could not load the model")
    else:
        _, version, source = service.state.loaded_model
        log.info("Loaded model version %s from %s", version, source)

    yield


app = FastAPI(
    title="EmissionLens AI",
    lifespan=lifespan,
)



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


@app.post("/predict")
def predict(sample: PredictionInput):
    model, version, _ = get_loaded_model()

    try:
        result = predict_co(model, sample, version)
    except Exception:
        log.exception("Prediction failed")
        raise HTTPException(500, "Prediction failed") from None

    return {
        "prediction_id": uuid.uuid4().hex,
        **result,
    }
