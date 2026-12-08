# EmissionLens AI

EmissionLens is an academic MLOps project for estimating industrial gas-turbine carbon monoxide (CO) emissions. It uses the UCI Gas Turbine CO and NOx Emission dataset (dataset 551, CC BY 4.0).

The project implements the machine learning lifecycle, including data versioning, experiment tracking, model registration, automated testing, Continuous Integration (CI), Continuous Deployment (CD), Continuous Training (CT) and model rollback.

The application includes a FastAPI backend and an integrated HTML, CSS and JavaScript frontend for predicting CO concentration.

## Live application

**Production URL:** https://emissionlens-ai.onrender.com

To use the application:

1. Open the website.
2. Enter the nine required measurements or click **Load Sample**.
3. Click **Predict CO**.
4. View the estimated CO concentration in mg/m3 and the loaded model version.

The predicted CO concentration is a model-based estimate, not a direct measurement.

The application is hosted on Render using a Docker image published to Docker Hub. The free hosting instance may require additional startup time after inactivity.

## Application architecture

EmissionLens uses an integrated architecture in which FastAPI serves both the website and the prediction API.

```text
User
  |
  v
Website (HTML, CSS, JavaScript)
  |
  v
FastAPI backend
  |
  +-- Input validation
  |
  +-- Approved MLflow champion model
  |
  v
CO prediction and model version
```

The main application files are:

- `app/main.py`: API endpoints, application startup and frontend integration.
- `app/schemas.py`: Input validation using Pydantic.
- `app/model_loader.py`: Environment selection, MLflow connection configuration and model loading.
- `ml/registry.py`: Champion retrieval, approval verification, training lineage validation and model compatibility checks.
- `app/predictor.py`: CO prediction logic.
- `app/templates/index.html`: Website structure.
- `app/static/style.css`: Website design.
- `app/static/script.js`: Frontend functionality and HTTP communication.
- `samples/valid_input.json`: Representative sample measurements.

The application loads its approved model at startup and reports the actual loaded model version. It becomes ready only after the model is successfully loaded and a representative prediction passes.

## Run the application locally

Use Python 3.12 and activate the project's virtual environment.

Install the runtime dependencies:

```powershell
python -m pip install -r requirements.txt
```

Generate a synthetic model for local testing:

```powershell
python -m ml.synthetic --out testmodel --version test-1
```

Configure the test environment in PowerShell:

```powershell
$env:APP_ENV="test"
$env:LOCAL_MODEL_DIR="testmodel"
```

Start the application:

```powershell
python -m uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/ in a browser.

Click **Load Sample** to populate the nine measurement fields, then click **Predict CO** to display the estimated concentration and loaded model version.

The synthetic model is intended exclusively for testing and must not be used in production.

## Run locally with the approved champion

Production mode retrieves the approved model from the shared MLflow registry hosted on DagsHub.

Authorized repository access and a personal DagsHub access token are required.

Configure the following environment variables in PowerShell:

```powershell
$env:APP_ENV="production"
$env:MODEL_NAME="EmissionLens-CO"
$env:MLFLOW_TRACKING_URI="https://dagshub.com/amarfarshoukh/EmissionLens.mlflow"
$env:MLFLOW_REGISTRY_URI=$env:MLFLOW_TRACKING_URI
$env:MLFLOW_TRACKING_USERNAME="YOUR_USERNAME"
```

Securely provide your personal DagsHub token through `MLFLOW_TRACKING_PASSWORD` in the same terminal session.

Never commit credentials to GitHub.

Start the application:

```powershell
python -m uvicorn app.main:app --reload
```

The application resolves the champion alias dynamically and loads the corresponding approved concrete model version.

The registry implementation verifies model readiness, approval status, source training run, feature order and prediction validity before the application becomes ready.

Open http://127.0.0.1:8000/ to generate predictions.

## Docker runtime configuration

The same Docker image supports both test and production modes through environment variables.

- Test mode loads a mounted synthetic model.
- Production mode retrieves the approved MLflow champion.

The Docker image includes the registry module and its indirect Python dependencies to preserve the existing ML implementation.

Training-related modules are included for import resolution only. The application does not execute model training or load training datasets during inference.

Training datasets, local model artifacts and credentials are excluded from the Docker build context.

The trained production model is not embedded in the Docker image. This allows model promotion and rollback to reuse the existing application image without rebuilding it.

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Prediction website |
| GET | `/health` | Application liveness |
| GET | `/ready` | Model readiness |
| GET | `/model-info` | Loaded model source and version |
| POST | `/predict` | CO prediction |
| GET | `/docs` | Interactive Swagger API documentation |

Invalid measurements are rejected with validation errors. If the model cannot be loaded, readiness and valid prediction requests return HTTP 503.

## Representative sample input

The website uses the measurements stored in `samples/valid_input.json`:

```json
{
  "AT": 4.5878,
  "AP": 1018.7,
  "AH": 83.675,
  "AFDP": 3.5758,
  "GTEP": 23.979,
  "TIT": 1086.2,
  "TAT": 549.83,
  "TEY": 134.67,
  "CDP": 11.898
}
```

These measurements can be used to demonstrate the prediction functionality.

## Application verification status

The following functionality has been implemented and verified:

- Frontend and backend integration.
- Input validation and prediction.
- Model version reporting.
- Model-unavailable error handling.
- DagsHub authentication and authorized model retrieval.
- Champion approval, readiness and training lineage verification.
- Model feature compatibility and startup prediction checks.
- Local inference using the approved MLflow champion.
- Automated prediction, validation and model-loading tests.
- Docker image build and container execution.
- HTTP container smoke tests in both test and production modes.
- Ruff code quality checks.
- Bandit security checks.
- Automated staging validation.
- Automated production deployment on Render.
- Live readiness, prediction and model-version verification.

### Automated test results

At the mandatory integration checkpoint on 7 December 2026, the complete local test suite on commit `5b00f3a` reported:

```text
331 passed, 4 warnings
```

All tests passed. The warnings originated from library dependencies and did not cause test failures.

The test suite covers application behavior, data validation, training, model registration, promotion decisions, deployment integration and rollback.

Following the optional monitoring integration, the complete test
suite was independently verified with the monitoring dependencies
installed: 352 tests passed, with 4 nonblocking dependency warnings.

### Verified model versions

| Environment | Model source | Version | Smoke test CO estimate (mg/m3) |
|---|---|---|---:|
| Local test | Synthetic model | test-1 | 1.5001 |
| Local production mode | MLflow champion | 1 | 3.2260 |
| Hosted production | MLflow champion | 1 | 3.2260 |

The approved production champion at this verification checkpoint was version 1, an ExtraTreesRegressor registered under `EmissionLens-CO`.

The hosted application was independently verified after the integration of Continuous Training and rollback.

## Local CI checks

Use Python 3.12. Create a virtual environment with `python -m venv .venv`, then activate it with `source .venv/bin/activate` on Bash or `.venv\Scripts\Activate.ps1` on PowerShell.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
ruff check .
bandit -q -r app common ml -ll
```

See [DEPLOYMENT.md](DEPLOYMENT.md#local-container-and-smoke-test) for the image build, temporary service and HTTP smoke test. The fixture uses this illustrative input:

```json
{"AT":6.86,"AP":1007.9,"AH":96.8,"AFDP":3.5,"GTEP":19.66,"TIT":1059.2,"TAT":550.0,"TEY":114.7,"CDP":10.6}
```

The data handoff includes a development example and the exact released data interface. See [data handoff](ml/README_data.md#6-handoff-to-experiments).

## Dataset versioning and Azure DVC storage

EmissionLens uses DVC to version its datasets. Dataset files are stored in Azure Blob Storage rather than committed directly to Git.

The DVC pipeline is defined in `dvc.yaml`, and `dvc.lock` records the dependencies and output hashes.

The configured remote is:

- Storage account: `wut2026`
- Container: `dvc`
- DVC remote: `azure://dvc/emissionlens-data`
- Authentication: SAS token supplied through `AZURE_STORAGE_SAS_TOKEN`

GitHub Actions uses the repository secret `AZURE_SAS_TOKEN` and exposes it to DVC as `AZURE_STORAGE_SAS_TOKEN`. Never commit or publish the token.

### Teammate setup

Follow the [clean-clone retrieval and validation instructions](ml/README_data.md#retrieve-the-datasets). Use `dvc pull data/processed` to fetch the existing release bundle. The parallel row-provenance revision has individual pointers and its own [retrieval instructions](ml/README_data.md#parallel-row-provenance-revision).

### Dataset versions

| Snapshot | Years | Purpose |
|---|---|---|
| v1 | 2011–2012 | Initial training baseline |
| v2 | 2011–2014 | Expanded training dataset |
| eval_2015 | 2015 | Held-out evaluation dataset |

To reproduce the original data in a clean **Linux** checkout, including WSL with a Linux Git checkout:

```bash
dvc repro
```

Run the read-only raw audit after reproduction. Run either validation command after pulling the prepared snapshots:

```bash
python -m ml.audit_data
python -m ml.validate --dataset-version v1
python -m ml.validate --dataset-version v2
```

The audit reads `data/raw`. To check original row order as well as released checksums, add `--raw-dir data/raw` to the validation commands.

## Branch flow and GitHub Actions

Start `feature/*` branches from `dev`. Submit reviewed PRs to `dev`, then promote `dev` to `staging` and `main` through reviewed PRs.

```text
feature/*
    |
    v
   dev
    |
    v
 staging
    |
    v
   main
```

Keep required CI checks on the three long-lived branches. CI runs the `test`, `lint` and `docker` jobs in that order.

| Workflow | Trigger | Purpose |
|---|---|---|
| `ci.yml` | PR targeting dev, staging or main | Automated tests, Ruff, Bandit, Docker build and container smoke testing |
| `prepare-data.yml` | Manual dispatch or qualifying push to dev | Data preparation, auditing, validation and DVC publication |
| `staging.yml` | Push to staging | Validate the release candidate using the reusable CI workflow |
| `deploy.yml` | Push to main | Build, test, publish, deploy and verify the production image |
| `train.yml` | Manual dispatch from main | Retrieve and validate a selected dataset, retrain, evaluate and promote or retain the champion |
| `rollback.yml` | Manual dispatch from main | Restore and verify a previously approved model |

All six workflows have been implemented.

PR verification checks run without production cloud credentials. Credentials required for authorized data, registry and deployment operations are supplied securely through GitHub Actions secrets.

See [CI review evidence](DEPLOYMENT.md#ci-review-evidence) for the required checks, historical demonstration and teammate review.

## Continuous Deployment

The production deployment process is automated after application changes reach the `main` branch.

```text
GitHub Actions
      |
      v
Build and test Docker image
      |
      v
Publish image to Docker Hub
      |
      v
Deploy exact image on Render
      |
      v
Verify readiness and live prediction
```

Each production image is tagged with the Git commit SHA to identify the source-code version used to build it.

The exact runnable image digest is used to deploy and verify the correct image on Render.

The production workflow also confirms that the application has loaded the expected approved MLflow model version.

Normal production releases do not require manual Docker image publishing or manual Render deployment.

### Verify the production application

Open https://emissionlens-ai.onrender.com and submit a sample prediction.

The live application can also be verified using:

```bash
python -m scripts.verify_deploy --url https://emissionlens-ai.onrender.com --expect-version 1 --timeout 180
```

Version 1 was the approved production model at the mandatory verification checkpoint. Replace this value with the independently confirmed expected model version after future model changes.

The script verifies application readiness, model version and a successful live prediction.

See [deployment documentation](DEPLOYMENT.md#continuous-deployment-and-production-hosting) for hosting configuration, deployment credentials, exact image identifiers, production release evidence and reproduction instructions.

## Continuous Training and model promotion

Continuous Training is triggered manually through GitHub Actions.

The workflow retrieves and validates the selected DVC dataset, evaluates the current champion, trains a candidate when required and compares the candidate against the champion using the frozen quality gates.

A candidate is promoted only when it satisfies the predefined approval criteria. Otherwise, the current champion remains unchanged.

Following an approved model promotion, the existing application image can be redeployed to load the new champion. A model-only update does not require rebuilding the Docker image.

### Official V2 retraining result

The official V2 candidate was trained and evaluated using the real UCI dataset.

The candidate did not satisfy the frozen quality gates and was rejected.

Production retained the approved model version 1. No quality gates were weakened and no unnecessary production model deployment was performed.

### Controlled promotion and rollback demonstration

Successful promotion and rollback were demonstrated separately in an isolated local staging environment using synthetic datasets and a separate MLflow registry.

The demonstration reused the verified production Docker image and existing model lifecycle logic.

| Demonstration stage | Loaded model version |
|---|---|
| Initial staging champion | 1 |
| After successful promotion | 2 |
| After successful rollback | 1 |

Live staging predictions and model-version checks passed after promotion and rollback.

The production application and production registry remained unchanged.

Actual model-only promotion and rollback on Render were not executed because the official V2 candidate did not qualify for promotion.

See [experiment documentation](ml/README_experiments.md) for training runs, evaluation metrics, frozen quality gates, model decisions, workflow execution evidence and the controlled staging demonstration.

## Docker Hub and handoffs

The shared image repository is [zahraatar/emissionlens](https://hub.docker.com/r/zahraatar/emissionlens).

See [Docker Hub setup and image publishing](DEPLOYMENT.md#docker-hub-setup-and-image-publishing) for the bootstrap procedure.

- **Person A** owns data preparation, DVC and Azure storage, Docker infrastructure, CI and twelve-factor documentation.
- **Person B** owns experiments, training, scoring, MLflow tracking and registry, frozen quality gates, promotion tests, CT and rollback.
- **Person C** owns the website, request validation, champion loading, readiness, application tests, staging, CD, the deployment helper and live verification.

## Project documentation and evidence

| Resource | Content |
|---|---|
| [DEPLOYMENT.md](DEPLOYMENT.md) | CI, Docker, hosting, CD, image identifiers, deployment verification, recovery and twelve-factor mapping |
| [ml/README_data.md](ml/README_data.md) | Dataset source, audit, versioning, DVC and Azure retrieval |
| [ml/README_experiments.md](ml/README_experiments.md) | Model experiments, evaluation metrics, CT, promotion decisions and rollback |
| [GitHub Actions](https://github.com/emissionlens/EmissionLens/actions) | Automated workflow execution results |
| [Docker Hub image tags](https://hub.docker.com/r/zahraatar/emissionlens/tags) | Published versioned Docker images |
| [Live application](https://emissionlens-ai.onrender.com) | Hosted inference and loaded model version |

The mandatory implementation has been verified through reviewed pull requests, automated tests, dataset versioning, tracked experiments, production deployment, actual V2 retraining and candidate rejection, controlled promotion and rollback, and live inference verification.

## Optional monitoring and observability

The project includes an optional monitoring implementation that extends
the application with:

- Structured JSON logging using Structlog.
- Request tracing and prediction logging.
- Docker log rotation and filtering.
- Model-specific feature drift detection.
- Prometheus metrics.
- A six-panel Grafana dashboard.
- Controlled traffic replay.

The monitoring infrastructure runs locally using Docker Compose and
is disabled by default in production.

The existing production Dockerfile, deployment workflows, prediction
logic and model-loading mechanisms remain unchanged.

The controlled monitoring demonstration successfully verified drift
detection and recovery, request tracing, metrics collection and
application functionality without Prometheus and Grafana.

See [Monitoring documentation](monitoring/README.md) for setup
instructions, verification results and dashboard screenshots.