# EmissionLens - Optional Monitoring

## Overview

This optional bonus implementation extends the existing EmissionLens
application with structured logging, application metrics, model-specific
feature drift monitoring and a local Grafana dashboard.

The monitoring implementation follows the professor's monitoring
exercise, adapted from classification to CO regression.

Monitoring is disabled by default and does not introduce additional
requirements into the existing production deployment.

## Implemented features

- Structured JSON logging using Structlog.
- Request ID generation, propagation and correlation.
- Prediction and error logging.
- Docker log rotation and log filtering.
- Integration of existing model-specific drift monitoring.
- Prometheus instrumentation and the /metrics endpoint.
- Independent local Docker Compose monitoring infrastructure.
- Automatically provisioned six-panel Grafana dashboard.
- Controlled traffic replay.
- Automated tests and demonstration evidence.

The existing prediction logic, validation, model loading, quality gates,
CT and rollback mechanisms remain unchanged.

## Architecture

```text
EmissionLens FastAPI application
          |
          +-- Structured JSON logs --> Docker log rotation
          |
          +-- Model-specific drift monitor
          |
          +-- /metrics
                  |
              Prometheus
                  |
                Grafana
```

## Implementation files

| File | Purpose |
|---|---|
| app/monitoring_logging.py | Optional structured logging and request tracing |
| app/monitoring_drift.py | Connect the loaded model to its reference profile |
| app/monitoring_metrics.py | Prometheus metrics and drift collection |
| app/main.py | Minimal monitoring integration |
| requirements-monitoring.txt | Optional monitoring dependencies |
| monitoring/Dockerfile | Independent monitoring image |
| monitoring/Dockerfile.dockerignore | Restricted monitoring build context |
| monitoring/compose.yml | Local monitoring services and log rotation |
| monitoring/prometheus.yml | Prometheus scrape configuration |
| monitoring/grafana-datasource.yml | Automatic data source provisioning |
| monitoring/grafana-dashboards.yml | Automatic dashboard provisioning |
| monitoring/dashboards/emissionlens.json | Version-controlled Grafana dashboard |
| scripts/replay_monitoring.py | Controlled local prediction traffic |

## Local setup

Run the following commands from the repository root using PowerShell
with Docker Desktop running and the Python environment activated.

Install optional dependencies:

```powershell
python -m pip install -r requirements-dev.txt -r requirements-monitoring.txt
```

Build the independent monitoring image:

```powershell
docker compose -p emissionlens-monitoring -f monitoring/compose.yml build api
```

Pull the monitoring services:

```powershell
docker compose -p emissionlens-monitoring -f monitoring/compose.yml pull prometheus grafana
```

Provide authorized MLflow credentials and a local Grafana password
through temporary environment variables.

```powershell
$env:MONITORING_MLFLOW_USERNAME = Read-Host "DagsHub username"

$token = Read-Host "DagsHub token" -AsSecureString

$env:MONITORING_MLFLOW_PASSWORD = [System.Net.NetworkCredential]::new("", $token).Password

Remove-Variable token

$password = Read-Host "Local Grafana admin password" -AsSecureString

$env:MONITORING_GRAFANA_PASSWORD = [System.Net.NetworkCredential]::new("", $password).Password

Remove-Variable password
```

Start the stack:

```powershell
try {
    docker compose -p emissionlens-monitoring -f monitoring/compose.yml up -d --no-build

    if ($LASTEXITCODE -ne 0) {
        throw "Monitoring stack startup failed"
    }
}
finally {
    Remove-Item Env:MONITORING_MLFLOW_USERNAME -ErrorAction SilentlyContinue
    Remove-Item Env:MONITORING_MLFLOW_PASSWORD -ErrorAction SilentlyContinue
    Remove-Item Env:MONITORING_GRAFANA_PASSWORD -ErrorAction SilentlyContinue
}
```

The default configuration retrieves the genuine approved champion
from the shared MLflow registry for local inference.

No registry writes or production deployments are performed.

| Service | Local URL |
|---|---|
| EmissionLens | http://localhost:8002 |
| Metrics | http://localhost:8002/metrics |
| Prometheus | http://localhost:9091 |
| Grafana | http://localhost:3001 |
| Dashboard | http://localhost:3001/d/emissionlens-monitoring |

All published ports are bound to the local loopback interface.

## Structured logging

The optional logging implementation produces JSON application events.

Prediction events include:

- Request ID and prediction ID.
- Loaded model version.
- Predicted CO concentration.
- Prediction latency.
- Number of features and missing values.
- Timestamp and log level.

Request completion events include:

- Request ID.
- HTTP method and registered route.
- Response status.
- Request duration.

Failed requests are logged at error level.

Raw input rows, credentials and arbitrary query strings are not logged.

Docker log rotation is configured to retain up to three log files,
each limited to 10 MB.

### Search and filter logs

```powershell
$logs = docker compose -p emissionlens-monitoring -f monitoring/compose.yml logs --no-log-prefix --tail 10000 api |
    ForEach-Object {
        try {
            $_ | ConvertFrom-Json -ErrorAction Stop
        }
        catch {}
    }
```

Display failed requests:

```powershell
$logs |
    Where-Object {
        $_.level -eq "error" -and $_.event -eq "request_completed"
    }
```

Trace one prediction:

```powershell
$prediction = $logs |
    Where-Object { $_.event -eq "prediction_made" } |
    Select-Object -Last 1

$logs |
    Where-Object { $_.request_id -eq $prediction.request_id }
```

Count predictions by model version:

```powershell
$logs |
    Where-Object { $_.event -eq "prediction_made" } |
    Group-Object model_version |
    Select-Object Name, Count
```

These counts represent the retrieved log history.

## Prometheus metrics

| Metric | Type | Labels |
|---|---|---|
| http_requests_total | Counter | method, path, status |
| http_request_duration_seconds | Histogram | path |
| predictions_total | Counter | model_version |
| co_prediction_mg_m3 | Histogram | model_version |
| model_info | Gauge | model_version |
| feature_drift | Gauge | feature, model_version |
| drift_ready | Gauge | None |
| drift_window_count | Gauge | None |

The CO histogram replaces the classification-specific prediction
distribution in the original monitoring exercise.

Request IDs, prediction IDs and raw feature values are not metric labels.

## Drift monitoring

The existing ML monitoring implementation is reused without changing
its calculation or configuration.

| Parameter | Value |
|---|---|
| Method | Total Variation Distance |
| Features | 9 |
| Reference | Loaded model's training reference profile |
| Window size | 500 successful predictions |
| Recalculation interval | 100 observations |
| Drift threshold | 0.20 |

The reference profile is retrieved for the concrete model version
actually loaded, rather than resolving the champion alias again.

Reference retrieval runs independently of application readiness.

Invalid requests and failed predictions do not enter the drift window.

Drift scores are unavailable until the initial window is full.
Unavailable scores are not reported as zero drift.

The monitoring window is process-local and resets when the application
restarts and initializes a new model activation.

## Grafana dashboard

The dashboard contains six automatically provisioned panels:

1. Prediction requests per second.
2. HTTP 5xx server error rate.
3. Prediction request latency (P95).
4. CO prediction distribution.
5. Feature drift with a threshold line at 0.20.
6. Active model version.

Prometheus scrapes the application every five seconds.

The dashboard provisioning interval is 15 seconds to support polling
of the dashboard files mounted from the Windows host.

## Reproduce the controlled drift demonstration

Use the original V1 training dataset belonging to the loaded champion.

```powershell
$DATA = "data/releases/row-provenance-v1/v1.csv"

Get-FileHash $DATA -Algorithm MD5
```

Expected V1 MD5:

`de994c043605a0cef70292e3ee3b7319`

Confirm that the reference profile was initialized:

```powershell
docker compose -p emissionlens-monitoring -f monitoring/compose.yml logs --no-log-prefix api |
    Select-String -Pattern '"event": "drift_monitor_initialized"'
```

For a fresh monitoring activation, fill the initial observation window.
Check the current window count first and send the remaining observations
needed to reach 500.

Then replay three identical batches, changing only temperature in the
second batch.

Normal traffic:

```powershell
python -m scripts.replay_monitoring --file $DATA --limit 500 --shuffle --seed 42 --rate 20
```

Controlled shifted traffic:

```powershell
python -m scripts.replay_monitoring --file $DATA --limit 500 --shuffle --seed 42 --rate 20 --shift-at
```

Restore normal traffic:

```powershell
python -m scripts.replay_monitoring --file $DATA --limit 500 --shuffle --seed 42 --rate 20
```

Inspect /metrics and Grafana after each phase.

Do not send unrelated predictions during this comparison.

The replay script is restricted to the local monitoring API and checks
the expected loaded model version.

To demonstrate validation errors:

```powershell
python -m scripts.replay_monitoring --file $DATA --limit 5 --broken
```

The expected response is HTTP 422, preserving the application's
existing validation behavior.

## Verified demonstration results - 2026-12-07

The local monitoring application loaded the genuine approved
production champion, version 1.

Its smoke prediction matched the existing production application:

3.2259578333333336 mg/m3.

The controlled drift demonstration produced the following results
(rounded to six decimal places).

| Feature | Normal | Shifted | Recovered |
|---|---:|---:|---:|
| AT | 0.050093 | 1.000000 | 0.050093 |
| AP | 0.073158 | 0.073158 | 0.073158 |
| AH | 0.076093 | 0.076093 | 0.076093 |
| AFDP | 0.033973 | 0.033973 | 0.033973 |
| GTEP | 0.047967 | 0.047967 | 0.047967 |
| TIT | 0.075221 | 0.075221 | 0.075221 |
| TAT | 0.035025 | 0.035025 | 0.035025 |
| TEY | 0.057547 | 0.057547 | 0.057547 |
| CDP | 0.052100 | 0.052100 | 0.052100 |

Only AT crossed the drift threshold.

Restoring the original traffic restored its original TVD score exactly.
The other eight feature scores remained unchanged.

Additional observed results:

- 2,001 successful predictions recorded during the demonstration.
- Five invalid requests returned HTTP 422.
- JSON error filtering verified.
- Request and prediction log correlation verified.
- Prediction counting by model version verified.
- Docker log rotation configuration verified.
- Prometheus target reported UP.
- Grafana displayed all six panels.
- Predictions continued successfully with Prometheus and Grafana stopped.

The traffic was generated locally for controlled verification.
It does not represent naturally occurring production traffic.

## Demonstration evidence

- [Application metrics](evidence/application-metrics.png)
- [Feature drift and recovery](evidence/drift-recovery.png)

The original metrics snapshots are preserved separately under
artifacts/monitoring-demo/ on the demonstration machine.

## Automated verification

Before monitoring integration: 331 passing tests.

After monitoring integration: 352 passing tests.

The 21 additional tests cover:

- Structured logging and request correlation.
- Logging failure isolation.
- Concrete model reference retrieval.
- Drift window behavior and model activation.
- Monitoring failure isolation.
- Prometheus request and prediction metrics.
- Missing drift measurements.
- Independent metric registries.
- Disabled monitoring behavior.

Verification commands:

```powershell
python -m pytest -q

python -m ruff check .

python -m bandit -r app common ml -ll

python -m pip check
```

Ruff, dependency consistency and Git whitespace checks passed.

The scoped Bandit check reported no medium- or high-severity issues.
Three low-severity findings were outside the existing CI severity filter.

Four existing dependency warnings remained nonblocking.

## Production protection

The original production Dockerfile was used to build and test the
updated application independently.

The unchanged smoke verification script reported:

- Loaded fixture version: test-1.
- Valid CO prediction: 1.500136752122385 mg/m3.
- Monitoring disabled by default.
- /metrics returned HTTP 404.
- Structlog was not installed in the original image.
- Prometheus client was not installed in the original image.

The existing online production application was independently verified:

- Loaded model version: 1.
- CO prediction: 3.2259578333333336 mg/m3.

No production deployment was triggered by the local demonstration.

The existing GitHub Actions workflows, production Dockerfile,
production Docker ignore file, runtime requirements, deployment helpers,
model loader, prediction implementation and smoke verification script
were not modified.

Optional dependency-specific tests require requirements-monitoring.txt.
They may be skipped by the unchanged mandatory CI environment.

## Stop and reopen the monitoring stack

Stop the local services while retaining their containers and volumes:

```powershell
docker compose -p emissionlens-monitoring -f monitoring/compose.yml stop
```

Reopen existing containers:

```powershell
docker compose -p emissionlens-monitoring -f monitoring/compose.yml start
```

If containers must be recreated, provide the required credentials again.

Removing credentials from the PowerShell environment does not remove
credentials already supplied to existing containers.

Do not publish container environment variables or resolved Compose
configurations containing credentials.

## Scope and limitations

This is a partial bonus implementation limited to the agreed
monitoring features.

Authentication, authorization, rate limiting, prediction history,
ground-truth storage, integrated RMSE/MAE reporting, alert rules and
email notifications are outside this implementation's approved scope.

The independent ML performance calculation remains documented in
[ML monitoring documentation](../ml/README_monitoring.md).

Monitoring is process-local and intended for a single API worker
in the local demonstration environment.

Observations received before reference profile initialization are skipped.

The production deployment remains independent of the local monitoring stack.

## Contribution

The optional monitoring integration, local infrastructure, dashboard,
traffic replay, tests and demonstration were implemented by Person B,
following the agreed redistribution of bonus responsibilities and
Person C's application and deployment protection requirements.
