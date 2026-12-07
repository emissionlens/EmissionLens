# EmissionLens AI

EmissionLens is an academic MLOps project for estimating industrial gas-turbine carbon monoxide (CO) emissions. It uses the UCI Gas Turbine CO and NOx Emission dataset (dataset 551, CC BY 4.0).

The application includes a FastAPI backend and an integrated HTML, CSS and JavaScript frontend for predicting CO concentration.

The website, input validation, prediction endpoints and Docker container have been verified locally using both the synthetic test model and the approved MLflow champion. The application successfully retrieves the champion from DagsHub, validates it and reports its concrete model version. Dedicated automated application tests and production deployment on Render remain pending.

## Application architecture

EmissionLens uses an integrated architecture in which FastAPI serves both the website and the prediction API.

- `app/main.py`: API endpoints, application startup and frontend integration.
- `app/schemas.py`: Input validation using Pydantic.
- `app/model_loader.py`: Environment selection, MLflow connection configuration and model loading.
- `ml/registry.py`: Reused champion retrieval, approval verification, training lineage validation and model compatibility checks.
- `app/predictor.py`: CO prediction logic.
- `app/templates/index.html`: Website structure.
- `app/static/style.css`: Website design.
- `app/static/script.js`: Frontend functionality and HTTP communication.
- `samples/valid_input.json`: Representative sample measurements.

The application loads its model at startup and reports the actual loaded model version.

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

Securely provide your personal DagsHub token through
`MLFLOW_TRACKING_PASSWORD` in the same terminal session.
Never commit credentials to GitHub.

Start the application:

```powershell
python -m uvicorn app.main:app --reload
```

The application resolves the champion alias dynamically and
loads the corresponding approved concrete model version.

The registry implementation verifies model readiness,
approval status, source training run, feature order and
prediction validity before the application becomes ready.

Open http://127.0.0.1:8000/ to generate predictions.

## Docker runtime configuration

The same Docker image supports both test and production modes
through environment variables.

- Test mode loads a mounted synthetic model.
- Production mode retrieves the approved MLflow champion.

The Docker image includes the registry module and its indirect
Python dependencies to preserve the existing ML implementation.

Training-related modules are included for import resolution only.
The application does not execute model training or load training
datasets during inference.

Training datasets, local model artifacts and credentials are
excluded from the Docker build context.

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


## Application verification status

The following checks have passed locally:

- Frontend and backend integration.
- Input validation and prediction.
- Model version reporting.
- Model-unavailable error handling.
- DagsHub authentication and authorized model retrieval.
- Champion approval, readiness and training lineage verification.
- Model feature compatibility and startup prediction checks.
- Local inference using the approved MLflow champion.
- Docker image build and container execution.
- HTTP container smoke tests in both test and production modes.
- Ruff code quality checks.
- Bandit security scan at medium and high severity.
- All 247 existing automated tests.

### Verified model versions

| Environment | Model source | Version | Smoke test CO estimate (mg/m3) |
|---|---|---|---|
| Test | Local synthetic model | test-1 | 1.5001 |
| Production | MLflow champion | 1 | 3.2260 |

Both smoke tests passed using the same Docker image.

The approved champion verified during integration was version 1,
an ExtraTreesRegressor registered under EmissionLens-CO.

Dedicated automated application tests, automated deployment
workflows and the public Render deployment remain pending.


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

The data handoff includes a development example and the exact released data interface. See [data handoff](ml/README_data.md#6-handoff-to-experiments). The production URL is pending.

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

Start `feature/*` branches from `dev`. Submit reviewed PRs to `dev`, then promote `dev` → `staging` → `main` through PRs. Keep required CI checks on the three long-lived branches. CI runs the `test`, `lint` and `docker` jobs in that order.

| Trigger | Status | What runs |
|---|---|---|
| PR targeting `dev`, `staging` or `main` | Implemented | `ci.yml` runs the full current test suite, Ruff, Bandit, a Docker build and HTTP container smoke test. |
| Manual dispatch or push to `dev` with changes beyond `dvc.lock` | Implemented | `prepare-data.yml` checks out `dev`, audits the raw source files, verifies both original versions and their row order, uploads the original DVC outputs and opens an update PR if the lockfile changes. |
| Merge to `staging` | Pending, Person C | Validate the release candidate with the reusable CI workflow. |
| Merge to `main` | Pending, Person C | Publish an exact commit-tagged image, deploy and verify the loaded approved model with an HTTPS prediction. |
| Manual dataset-version dispatch | Pending, Person B | Fetch and validate DVC data, retrain and compare, then promote or retain the current champion. |
| Manual rollback dispatch | Pending, Person B | Restore a previously approved model and verify its live version. |

Only the original data upload step receives `AZURE_SAS_TOKEN` as `AZURE_STORAGE_SAS_TOKEN`. PR checks run without cloud credentials. See [CI review evidence](DEPLOYMENT.md#ci-review-evidence) for the required checks, historical demonstration and teammate review.

## Docker Hub and handoffs

Person A's shared image repository is [zahraatar/emissionlens](https://hub.docker.com/r/zahraatar/emissionlens). See [Docker Hub setup and image publishing](DEPLOYMENT.md#docker-hub-setup-and-image-publishing) for the bootstrap procedure. Person C owns automated production publishing and Render deployment.

- **Person B** owns experiments, training, scoring, MLflow tracking/registry, frozen quality gates, promotion tests, CT and rollback. See the [experiment evidence template](ml/README_experiments.md).
- **Person C** owns the website, request validation, champion loading, readiness, application tests, staging, CD, the deployment helper and live verification. See the [deployment handoff](DEPLOYMENT.md#deployment-and-recovery-handoff).
- **The team** records final evidence of a live approved prediction, both DVC versions, reviewed PRs and CI, the exact deployed image, initial model approval, actual v2 retraining, promotion, retention and rollback.

See [data documentation](ml/README_data.md) for the audit and version identifiers.
