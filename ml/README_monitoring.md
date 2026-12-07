# EmissionLens Model Monitoring

## Purpose

Person B provides reusable data drift and model performance
monitoring components.

The application and monitoring infrastructure consume these
components without duplicating their implementation.

## Data Drift Monitoring

### Reference profile

Each newly trained model receives a reference_profile.json
artifact in its MLflow training run.

The profile contains:

- Schema version
- Training dataset version
- Training DVC hash
- Training row count
- Source run ID
- Training and profile Git SHAs
- Ordered input features
- Fixed reference distributions
- Drift threshold

Profiles are generated exclusively from training inputs.

The locked evaluation dataset is not used to construct
reference distributions.

The original V1 champion profile was generated separately
and published to its existing training run.

### Drift calculation

Total Variation Distance:

TVD = 0.5 \* sum(abs(reference_probability - observed_probability))

Configuration:

- Reference quantile bins: up to 10
- Dedicated underflow and overflow bins
- Drift threshold: 0.20
- Observation window: 500
- Recalculation interval: 100 observations

Drift does not by itself establish performance degradation
or authorize automatic model promotion.

### Model activation

The application must resolve and load a concrete approved
model version.

Retrieve its associated reference profile:

```python
from ml.drift_loader import load_reference_profile
from ml.drift_monitor import DriftMonitor

profile = load_reference_profile(client, model_version)

monitor = DriftMonitor(
    model_version.version,
    profile,
)
```

Record validated input measurements after a successful
prediction:

```python
updated = monitor.observe(
    features,
    model_version=model_version.version,
)
```

The observe method returns a new monitoring snapshot when
drift is recalculated. Otherwise, it returns None.

The snapshot method provides the current monitoring state:

```python
state = monitor.snapshot()
```

Before 500 observations, ready is false and drift scores
are unavailable.

During model activation, promotion or rollback, create
a new monitor using the profile of the loaded model.

Activate the model and its monitor together. Requests
already in progress must retain their original model
and monitor references.

Do not mix observations from different model activations.

The monitor is thread-safe but process-local and in-memory.
A restart or new activation resets its observation window.

Multiple application processes do not share one window.

Missing or invalid profiles must be reported as monitoring
unavailability, not as zero drift.

The final application failure-handling policy must be
agreed during integration.

## Model Performance Monitoring

The performance module matches predictions and observed
ground-truth measurements by prediction ID.

Predictions must preserve the concrete model version
that originally generated the estimate.

### Prediction record

```json
{
  "prediction_id": "example-id",
  "model_version": "1",
  "predicted_co": 3.0
}
```

### Ground-truth record

```json
{
  "prediction_id": "example-id",
  "actual_co": 2.5
}
```

Both CO values use mg/m³.

Ground-truth measurements must come from actual
observations associated with the corresponding prediction.

Do not substitute predicted values for ground truth.

### Calculate performance

```python
from ml.performance import summarize_performance

result = summarize_performance(
    predictions,
    labels,
)
```

The result includes:

- Total prediction count
- Total label count
- Matched prediction count
- Unmatched predictions
- Unmatched labels
- Prediction and matched counts by model version
- Pending labels by model version
- RMSE by model version
- MAE by model version

Versions without matched labels report unavailable
metrics as None, not zero error.

Duplicate prediction IDs and duplicate label IDs are
rejected.

Malformed, nonfinite or negative CO values are rejected.

Delayed labels remain associated with the model version
that originally produced the prediction, even after
promotion or rollback.

The application adapts its actual response and storage
fields to this calculation contract.

### Storage and collection

This module does not create a database, API endpoint,
label collection service or persistent prediction history.

The caller provides a selected batch of prediction and
ground-truth records.

The final storage, retention and reporting interval must
be agreed with the application owner.

### Performance degradation

RMSE and MAE provide evidence of prediction accuracy.

Production performance must be interpreted with the
number and representativeness of matched observations.

The frozen CT quality gates remain unchanged.

No new automatic retraining trigger or production alert
threshold is introduced by this module.

## Team Integration Responsibilities

Person B:

- Training reference profile generation
- Profile lineage verification
- Model-specific profile retrieval
- Drift calculation
- Rolling-window drift monitoring
- Prediction-label matching
- Version-aware RMSE and MAE

Person C:

- Application lifecycle integration
- Prediction instrumentation
- Model and monitor activation
- Prediction and ground-truth collection integration

Person A:

- Prometheus integration
- Grafana dashboards
- Monitoring alerts and infrastructure

Exact metric names, storage fields, collection intervals
and application failure behavior are coordinated during
final team integration.

## Verification

The reusable monitoring components have automated tests.

The V1 reference profile was published and retrieved
from the shared MLflow instance.

A controlled drift simulation using genuine V1 training
observations detected an artificial temperature shift
without changing the scores of the other eight features.

Performance metrics are verified independently of the
application.

These checks do not establish live production monitoring.
