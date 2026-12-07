# Deployment, Recovery and Twelve-Factor Mapping

## Branch and CI configuration

The review flow is `feature/*` → `dev` → `staging` → `main`. Require a PR, at least one teammate's approving review, and the exact `test`, `lint` and `docker` checks on each long-lived branch. Keep the deletion and force-push restrictions active. Under [repository settings](https://github.com/ZahraaTarhini/EmissionLens/settings), open **Rules → Rulesets**, review the targets and bypass list, and confirm the approval count. The effective rules observed during the audit required the three checks but allowed zero approvals. Obtain a teammate's formal approval in GitHub before merging.

### CI review evidence

- [PR #7](https://github.com/ZahraaTarhini/EmissionLens/pull/7) was deliberately failing and closed without merging. The [CI run](https://github.com/ZahraaTarhini/EmissionLens/actions/runs/46879455394) shows `test` failing and the dependent checks skipped.
- Green hosted `test`, `lint` and `docker` runs exist for [dev](https://github.com/ZahraaTarhini/EmissionLens/actions/runs/46892297325), [staging](https://github.com/ZahraaTarhini/EmissionLens/actions/runs/46894394709) and [main](https://github.com/ZahraaTarhini/EmissionLens/actions/runs/46896595620). Those runs are historical. Open the new PR's **Checks** tab for its result and **Files changed → Review changes → Approve** for the teammate's recorded review.
- For a fresh grading demonstration, use a separate feature branch and a draft PR with a deliberate test failure. Capture the merge-blocked state, restore the test on the same branch and capture the green rerun. Close the demonstration PR. Keep protections active throughout.
- The DVC update PR is created with `GITHUB_TOKEN`. If its checks await workflow approval, an authorized maintainer can use **Approve and run workflows** on that PR. A teammate's code review is a separate approval.

## DVC and Azure Blob Storage

### Remote configuration

The DVC remote is configured in `.dvc/config`:

```ini
[core]
    remote = azure

['remote "azure"']
    url = azure://dvc/emissionlens-data
    account_name = wut2026
```

The remote uses:

- Storage account: `wut2026`
- Container: `dvc`
- Remote path: `emissionlens-data`
- Authentication environment variable: `AZURE_STORAGE_SAS_TOKEN`

The Azure SAS token is not stored in the repository.

The original data upload step in GitHub Actions receives the token from the `AZURE_SAS_TOKEN` repository secret and maps it to `AZURE_STORAGE_SAS_TOKEN`. Audit and source checks run before the upload step. The uploader targets the original pipeline's two outputs, `data/raw` and `data/processed`.

### Teammate dataset retrieval

Use the [clean-clone procedure](ml/README_data.md#retrieve-the-datasets) with the existing `azure` remote. A teammate records the checkout SHA, the two validation results and the DVC identity of the selected release. Share those results without sharing a credential. The [parallel revision](ml/README_data.md#parallel-row-provenance-revision) has a separate publication and retrieval procedure.

### Reproducing and uploading data

Use a clean Linux checkout to reproduce the original pipeline:

```bash
dvc repro
python -m ml.audit_data
python -m ml.validate --dataset-version v1 --raw-dir data/raw
python -m ml.validate --dataset-version v2 --raw-dir data/raw
```

To upload updated DVC outputs, authorized maintainers can run:

```bash
dvc push data/raw data/processed
```

Commit the DVC metadata files, such as `dvc.yaml` and `dvc.lock`, through the repository's normal feature-branch and pull-request process. Dataset contents remain in Azure Blob Storage.

## Local container and smoke test

Run with Python 3.12 and a Linux Docker engine. The fixture generator fits a small deterministic estimator on artificial rows and saves its artifact and version metadata under `testmodel/`. Load artifacts generated locally for the smoke test. The fixture service accepts the illustrative input in the README and gates model loading on `APP_ENV=test`. It reports 503 from `/ready` and `/model-info` until a valid fixture passes a startup prediction.

```bash
python -m pip install -r requirements-dev.txt
python -m ml.synthetic --out testmodel --version test-1
docker build -t emissionlens:local .
docker run -d --name emissionlens-smoke -p 127.0.0.1:8000:8000 \
  -v "${PWD}/testmodel:/models:ro" -e APP_ENV=test -e LOCAL_MODEL_DIR=/models emissionlens:local
python -m scripts.verify_deploy --url http://localhost:8000 --expect-version test-1 --timeout 90
docker stop emissionlens-smoke
docker rm emissionlens-smoke
```

In PowerShell, replace the volume argument with `-v "$($PWD.Path)/testmodel:/models:ro"` and run the Docker command on one line. The smoke script verifies readiness, the exact version from `/model-info`, and the prediction ID, unit, finite nonnegative estimate and model version from `/predict`. Inspect `docker logs emissionlens-smoke` before stopping it if a check fails. The Docker health check uses `/health` for process liveness.

## Docker Hub setup and image publishing

Use the shared [zahraatar/emissionlens](https://hub.docker.com/r/zahraatar/emissionlens) repository. The [tag listing](https://hub.docker.com/r/zahraatar/emissionlens/tags) includes the historical full-SHA tag beginning `32faea2`. Authorized maintainers configure `DOCKERHUB_USERNAME` and a scoped `DOCKERHUB_TOKEN` for push automation. Use a separate pull credential for hosting if needed.

Run the bootstrap commands from a clean, verified release commit after Persons B and C integrate the approved model and production application. The following example uses PowerShell. Enter the Docker Hub token at the login prompt.

```powershell
docker login -u zahraatar
$ReleaseSha = git rev-parse HEAD
docker build -t "zahraatar/emissionlens:${ReleaseSha}" .
docker push "zahraatar/emissionlens:${ReleaseSha}"
```

Record the full tag and digest, and have Person C verify that the hosting service can retrieve the image. An authorized teammate can run `docker pull zahraatar/emissionlens:<FULL_GIT_COMMIT_SHA>` for a known release.

These commands describe the initial manual image publishing procedure. Normal production releases are now handled automatically by the Continuous Deployment workflow described below.

## Continuous Deployment and production hosting

### 1. Overview

EmissionLens AI is a web application that estimates carbon monoxide (CO) concentration from air-quality measurements using a machine learning model.

The application consists of an HTML, CSS and JavaScript frontend and a FastAPI backend. Both are packaged in a Docker image.

The Docker image is stored in Docker Hub, while Render hosts and runs the application. The approved machine learning model is retrieved from the MLflow registry on DagsHub.

The deployment architecture is:

```text
GitHub repository
       |
       v
GitHub Actions (CI/CD)
       |
       v
Docker Hub (Docker image)
       |
       v
Render (running application)
       |
       +---- MLflow / DagsHub (approved champion model)
       |
       v
Public website (HTTPS)
```

GitHub Actions automatically builds, tests, publishes and deploys application updates when changes reach the `main` branch.

### 2. Render hosting configuration

| Setting | Configuration |
|---|---|
| Hosting platform | Render |
| Service name | `emissionlens-ai` |
| Service type | Image-backed web service |
| Region | Frankfurt |
| Instance type | Free |
| Production URL | https://emissionlens-ai.onrender.com |
| Docker repository | `zahraatar/emissionlens` |
| Image platform | `linux/amd64` |
| Readiness check | `/ready` |
| Model registry | MLflow on DagsHub |
| Registered model | `EmissionLens-CO` |

The application retrieves the approved champion model from MLflow during startup. It becomes ready only after successfully loading the model and performing a representative prediction.

The trained model is not embedded in the Docker image. This separates application deployment from model updates and allows Continuous Training and rollback to reuse the existing application image.

Render supplies the application's runtime port through the `PORT` environment variable.

The free instance may become inactive when it receives no traffic. Opening the website after inactivity may therefore require additional startup time.

### 3. Environment configuration and credentials

The following environment variables are configured in Render:

| Variable | Purpose |
|---|---|
| `APP_ENV` | Sets the application environment to `production`. |
| `MODEL_NAME` | Identifies the registered model, `EmissionLens-CO`. |
| `MLFLOW_TRACKING_URI` | Address of the MLflow tracking server. |
| `MLFLOW_REGISTRY_URI` | Address of the MLflow model registry. |
| `MLFLOW_TRACKING_USERNAME` | Authorized MLflow account. |
| `MLFLOW_TRACKING_PASSWORD` | Authentication credential for MLflow. |

The application receives its configuration and credentials at runtime. Confidential credentials are not stored in the source code or Docker image.

The following GitHub Actions repository secrets are used by the production deployment workflow:

| Secret | Purpose |
|---|---|
| `DOCKERHUB_USERNAME` | Authorized Docker Hub account. |
| `DOCKERHUB_TOKEN` | Authenticates Docker image publishing. |
| `MLFLOW_TRACKING_URI` | Connects the workflow to MLflow. |
| `MLFLOW_TRACKING_USERNAME` | Authorized MLflow account. |
| `MLFLOW_TRACKING_PASSWORD` | Authenticates registry access. |
| `RENDER_DEPLOY_HOOK` | Triggers a deployment on Render. |
| `RENDER_API_KEY` | Allows the workflow to check deployment status through the Render API. |

The following GitHub Actions repository variables are configured:

| Variable | Purpose |
|---|---|
| `APP_URL` | Public production application URL. |
| `MODEL_NAME` | Registered model name. |
| `RENDER_SERVICE_ID` | Identifies the Render web service. |

Only configuration names and nonconfidential information are documented here. Secret values must never be committed to Git or exposed in workflow logs.

### 4. Staging validation workflow

Workflow file: `.github/workflows/staging.yml`

Trigger: A push to the `staging` branch, normally resulting from an approved pull request.

The staging workflow reuses the existing CI workflow to perform:

- Automated tests.
- Code linting and security checks.
- Docker image building.
- Controlled test-model generation.
- Container startup and smoke testing.
- Test container cleanup.

The smoke test verifies that the application starts correctly, accepts valid input and returns a prediction with the expected test-model version.

Staging acts as a validation environment before production. It does not deploy or modify the live application.

### 5. Production deployment workflow

Workflow file: `.github/workflows/deploy.yml`

Trigger: A push to the `main` branch, normally resulting from an approved pull request from `staging`.

The workflow automatically performs the following operations:

1. Checks out the production source code.
2. Runs the required CI verification checks.
3. Builds and smoke-tests the Docker image.
4. Assigns the Git commit SHA as the Docker image tag.
5. Authenticates with Docker Hub and publishes the image.
6. Resolves the exact runnable image digest.
7. Retrieves the expected champion model version from MLflow.
8. Triggers Render to deploy the exact verified Docker image.
9. Waits for the specific Render deployment to succeed.
10. Checks application readiness.
11. Performs a real prediction and verifies the expected model version.
12. Records the verified release information.

The production application is automatically updated after a successful deployment. Its public URL remains unchanged.

No manual Docker build, image publishing or Render deployment is required during a normal production release.

Production CD, Continuous Training and rollback use the shared concurrency group:

```yaml
concurrency:
  group: production-model-and-deployment
  cancel-in-progress: false
```

This prevents these workflows from executing production changes simultaneously.

### 6. Docker image versioning and identification

Every production Docker image has a repository name, a tag and a digest.

- **Repository name:** Identifies the application image repository, `zahraatar/emissionlens`.
- **Commit tag:** Uses the Git commit SHA as the Docker image tag. This establishes which source-code commit was used to build the image.
- **Image digest:** A SHA-256 fingerprint that identifies the exact image content.

A tag provides traceability between the source code and the Docker image. A digest provides exact image identification and is used to verify the deployed image.

Docker Hub may publish an image index containing the runnable image and additional build metadata. The image index and the runnable image have different digests.

During the initial automated deployment demonstration, Render successfully deployed the runnable image, but the workflow compared its digest against the overall image index digest. This caused deployment verification to fail despite the application being deployed.

The workflow was corrected to build explicitly for `linux/amd64`, inspect the published image index and extract the digest of the corresponding runnable image using `jq`.

The exact runnable image reference is then supplied to Render.

This ensures that deployment verification compares the expected and actual digests of the same image.

### 7. Verified production release evidence

The Continuous Deployment demonstration was successfully completed using the following production release:

| Property | Recorded value |
|---|---|
| GitHub repository | `emissionlens/EmissionLens` |
| Production workflow | Production Deployment #9 |
| Pull request | #32 |
| Commit SHA | `f7fe8c573db384ac5634a3ea3a8036a6e5104c60` |
| Render service ID | `srv-dcaudtgjo6nc73cnn0og` |
| Render deployment ID | `dep-dcb818ojo6nc73doibe0` |
| Loaded model version | `1` |
| Deployment verification status | Verified |

Docker image tag:

```text
docker.io/zahraatar/emissionlens:f7fe8c573db384ac5634a3ea3a8036a6e5104c60
```

Published image index digest:

```text
sha256:e83ced1b4d1e455eba671c477da8eed1cb3e07431b2b2b00168514672e731f6e
```

Verified runnable image digest:

```text
sha256:32d2cd123581916dc5a4cba9602dd9a2ea1738808c76e7ffa37a992296996832
```

Exact deployed image reference:

```text
docker.io/zahraatar/emissionlens@sha256:32d2cd123581916dc5a4cba9602dd9a2ea1738808c76e7ffa37a992296996832
```

The demonstration included a meaningful frontend change that added an explanation clarifying that the predicted CO value is a model-based estimate rather than a direct measurement.

The change was promoted through reviewed pull requests from the feature branch to `dev`, `staging` and `main`.

The production workflow automatically built, published and deployed the updated application and successfully verified model version 1.

Evidence can be inspected through:

- [GitHub Actions](https://github.com/emissionlens/EmissionLens/actions)
- [Production pull request #32](https://github.com/emissionlens/EmissionLens/pull/32)
- [Docker Hub image tags](https://hub.docker.com/r/zahraatar/emissionlens/tags)
- [Live application](https://emissionlens-ai.onrender.com)

The production workflow saves release information in two files:

- `release.json`: Verified deployment identity, image reference, model version, application URL and verification status.
- `release-image.txt`: Exact deployed image reference.

These files are available in the workflow's downloadable production release artifact.

The release recorded above is historical demonstration evidence. Future application releases and model promotions may change the deployed image or loaded model version.

### 8. Reproducing a production release

To release a new application change:

1. Update the local `dev` branch.
2. Create a feature branch.
3. Implement, test and commit the change.
4. Push the feature branch and open a pull request to `dev`.
5. Obtain a teammate's approval and confirm that CI passes.
6. Merge the pull request.
7. Open and merge a reviewed pull request from `dev` to `staging`.
8. Confirm that the staging workflow passes.
9. Open and merge a reviewed pull request from `staging` to `main`.
10. Open GitHub Actions and inspect the Production Deployment workflow.
11. Confirm that deployment and live verification succeed.
12. Open the public application URL and perform a prediction.

The branch promotion process requires human review. All subsequent Docker image building, publishing, deployment and verification operations are automated.

To retrieve the exact Docker image used in the verified demonstration:

```bash
docker pull zahraatar/emissionlens@sha256:32d2cd123581916dc5a4cba9602dd9a2ea1738808c76e7ffa37a992296996832
```

To inspect the published image index and its platform-specific images:

```bash
docker buildx imagetools inspect zahraatar/emissionlens:f7fe8c573db384ac5634a3ea3a8036a6e5104c60
```

### 9. Verifying the live application

Open the production website:

https://emissionlens-ai.onrender.com

Select **Load Sample**, then submit a prediction. Confirm that the application returns a CO concentration estimate and the expected approved model version.

The application provides the following verification endpoints:

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Displays the application website. |
| `/health` | GET | Checks whether the application process is running. |
| `/ready` | GET | Checks whether the approved model is loaded and operational. |
| `/model-info` | GET | Reports the actual model version loaded in memory. |
| `/predict` | POST | Validates input measurements and returns a CO prediction and model version. |

For direct inspection:

- https://emissionlens-ai.onrender.com/health
- https://emissionlens-ai.onrender.com/ready
- https://emissionlens-ai.onrender.com/model-info

Automated live verification can also be performed from the repository:

```bash
python -m scripts.verify_deploy --url https://emissionlens-ai.onrender.com --expect-version 1 --timeout 180
```

The verification script checks:

- Application readiness.
- The actual loaded model version.
- A successful prediction using valid representative measurements.
- A finite, nonnegative CO prediction.
- The prediction ID and expected measurement unit.
- Consistency between the expected model version and the returned model version.

Model version `1` corresponds to the initial verified deployment. Replace it with the expected approved version after a successful model promotion or rollback.

### 10. Shared deployment helper for Continuous Training and rollback

File: `scripts/deploy_render.py`

The deployment helper is shared between Continuous Deployment, Continuous Training and rollback.

It provides two main functions:

| Function | Purpose |
|---|---|
| `get_live_image()` | Retrieves the exact currently deployed Docker image reference from Render. |
| `deploy_and_verify(image, expected_version)` | Deploys the specified image, waits for completion, checks readiness, performs a live prediction and verifies the expected model version. |

The helper triggers deployment through the Render deploy hook and checks the status of the specific deployment using the Render API.

It verifies that the actual deployed image digest matches the requested image digest.

For authorized deployment operations, the helper can also be executed directly. The following examples use Bash and assume that the required environment variables and credentials have already been configured securely.

Retrieve the currently deployed image reference:

```bash
python -m scripts.deploy_render --current-image
```

Deploy an exact image and verify the expected model version:

```bash
python -m scripts.deploy_render \
  --image "$IMAGE_REF" \
  --expect-version "$EXPECTED_VERSION" \
  --output release.json
```

Here, `IMAGE_REF` represents the exact Docker image reference, and `EXPECTED_VERSION` represents the approved model version that should be loaded by the application.

Manual deployments must be coordinated with the team to avoid interfering with active production workflows.

When Continuous Training promotes a new champion model, the existing verified application image can be redeployed without rebuilding it. During startup, the application retrieves the newly approved champion from MLflow.

The same mechanism can be used during rollback to restore a previously approved model.

In both cases, the deployment is considered successful only after readiness, prediction and model-version verification pass.

## Deployment and recovery handoff

- **Person B, CT and recovery.** Document the trusted manual dataset-version trigger, DVC validation, frozen gates and decisions, and promotion or retention. Serialize production CD, CT and rollback. Record the last good image and approved model version. If readiness or live verification fails after promotion, restore the previous approved version and image as appropriate, refresh, verify with a live prediction and record the recovery result. Document escalation if recovery fails.

Keep production registry and hosting credentials in the runtime or GitHub secrets. Coordinate model identity, registry credentials and schemas with Person B before completing the production app.

## Twelve-factor mapping

| Factor | Current foundation and production handoff |
|---|---|
| 1. Codebase | One GitHub repository with reviewed PRs and a common branch flow. |
| 2. Dependencies | Pinned direct dependencies in requirements files. The slim runtime image excludes CI and data tooling. |
| 3. Config | `.env.example` describes test fixture settings. Supply them in the environment at runtime. Keep cloud credentials outside Git. |
| 4. Backing services | DVC uses a configured Azure Blob remote. The production inference service will use the shared MLflow registry. The smoke service only needs its mounted fixture. |
| 5. Build, release, run | CI builds and tests the image. The production release will pair an exact image identity with runtime configuration and a verified deployment. |
| 6. Processes | One nonroot Uvicorn process serves HTTP. Fixture state is loaded on startup and discarded on exit. |
| 7. Port binding | The container binds its HTTP service to `PORT` (default `8000`). |
| 8. Concurrency | The fixture uses one worker. Production replica sizing is a deployment task. |
| 9. Disposability | Uvicorn receives signals directly through `exec`. A new process checks the mounted model before becoming ready. |
| 10. Dev/prod parity | Use the same Dockerfile in local verification and PR CI. Production will use the same packaging with the registry configured at runtime. |
| 11. Logs | Service and fixture startup logs go to stdout for collection by the runtime. |
| 12. Admin processes | Data download, preparation and validation run as separate commands. Training, promotion and rollback will run separately from the web process. |

## Model lifecycle verification evidence

See [ML experiments and model lifecycle documentation](ml/README_experiments.md)
for the frozen quality gates, hosted CT results, official V2 candidate
rejection, controlled staging promotion, rollback and production
isolation verification.

Model-only CT and rollback operations reuse the existing immutable
application image and share the production concurrency group with CD.

Successful promotion and rollback were demonstrated in isolated local
staging because the official V2 candidate failed the frozen quality gates.

