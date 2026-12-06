# Builds the EmissionLens runtime image, including the backend,
# frontend, shared configuration, representative sample input
# and ML modules required for approved champion inference.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /srv
RUN useradd --create-home --uid 10001 appuser

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY common ./common
COPY samples ./samples

# Include indirect training and promotion dependencies
# required by registry.py to preserve Person B's existing
# implementation without modifying the training pipeline. (instead of editing her work by lazy import)
#
# These modules are imported for dependency resolution.
# No model training or dataset loading occurs during inference.
# Only the ML modules allowed by .dockerignore are copied.
COPY ml ./ml

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:%s/health'%os.environ.get('PORT','8000'),timeout=3)"

# The test fixture is mounted at runtime. Bind to $PORT.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --no-access-log"]
