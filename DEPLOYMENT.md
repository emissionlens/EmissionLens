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

## Deployment and recovery handoff

- **Person C, staging.** On merges to `staging`, validate the release-candidate container using the shared CI checks and fixture. Hosted staging is optional.
- **Person C, production.** On merges to `main`, select or build a verified image, publish by commit SHA or digest, deploy that exact image to Render, wait for the specific deployment and readiness, and verify a live prediction against the expected concrete champion version. Record the HTTPS URL, release identity, provider settings, runtime variable names and reproduction steps. Supply a reusable deployment or refresh helper for Person B.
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
