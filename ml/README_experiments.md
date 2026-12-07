# EmissionLens — ML Experiments

## Objective

Estimate carbon monoxide (CO) concentration in mg/m³ using nine numerical gas turbine operating features.

## Chronological development strategy

- V1: train on 2011 and validate on 2012.
- V2: train on 2011–2013 and validate on 2014.
- Locked evaluation: 2015, excluded from fitting, tuning and model selection.

## Preliminary experiment results

| Dataset | Model                |   RMSE |    MAE |      R² | Fit time (s) |
| ------- | -------------------- | -----: | -----: | ------: | -----------: |
| V1      | Dummy                | 2.5966 | 1.3195 | -0.1016 |       0.0004 |
| V1      | Ridge                | 1.8909 | 1.0078 |  0.4158 |       0.0060 |
| V1      | HistGradientBoosting | 1.6328 | 0.9243 |  0.5644 |       0.3159 |
| V1      | Extra Trees          | 1.6201 | 0.8906 |  0.5711 |       1.2044 |
| V2      | Dummy                | 2.0112 | 1.0681 | -0.0044 |       0.0006 |
| V2      | Ridge                | 1.4456 | 0.8284 |  0.4811 |       0.0066 |
| V2      | HistGradientBoosting | 1.4165 | 0.8567 |  0.5018 |       0.3830 |
| V2      | Extra Trees          | 1.3124 | 0.7550 |  0.5723 |       3.7921 |

RMSE and MAE are expressed in mg/m³. Training times are single-threaded wall-clock measurements.

Reproduce the experiments using `python -m ml.experiments`.

## Model selection

ExtraTreesRegressor was selected because it achieved the lowest RMSE and MAE and the highest R² on both chronological development splits, while requiring less than four seconds of training in the recorded experiments.

Frozen hyperparameters:

- n_estimators: 100
- min_samples_leaf: 2
- random_state: 42
- n_jobs: 1

## Evaluation metrics

RMSE is the primary metric because it penalizes large CO estimation errors more strongly and is expressed in the same unit as the target. Lower RMSE is better.

MAE and R² are secondary metrics.

Predictions must be finite and are clipped at zero to ensure nonnegative CO estimates.

## Frozen quality gates

The policy is stored in `ml/quality_gates.json`.

- Absolute RMSE ceiling: 2.00 mg/m³.
- Minimum relative improvement: 2%.
- Initial champion: must satisfy the absolute RMSE ceiling.
- Subsequent candidates: must satisfy both gates.

The RMSE ceiling provides approximately 23% tolerance above the worst Extra Trees development RMSE of 1.6201, allowing for possible temporal distribution shifts.

Relative improvement (%) = 100 × (champion RMSE − candidate RMSE) / champion RMSE.

If champion RMSE is zero, reject promotion under the relative improvement rule. Invalid or nonfinite metrics also prevent approval.

These gates were selected before evaluating the locked 2015 dataset and must not be relaxed based on its results.

## Official model lifecycle

The following sections record official training, model registration, continuous training, promotion decisions and rollback verification.

## Official V1 baseline — 2026-12-05

### Dataset reproducibility

- Azure storage account: wut2026
- DVC remote: azure://dvc/emissionlens-data
- V1: 15,039 training observations (2011–2012)
- V2: 29,349 training observations (2011–2014)
- Locked evaluation: 7,384 observations (2015)
- All three releases passed provenance verification.
- All three releases were retrieved independently using a fresh
  local clone with an empty DVC cache.
- Downloaded MD5 hashes matched the original releases.

### Official training results

| Metric | Result |
|---|---:|
| RMSE | 1.5545943748414253 |
| MAE | 0.9582909926191999 |
| R2 | 0.5161034221315782 |
| Training time (seconds) | 2.162173699995037 |
| Maximum allowed RMSE | 2.0 |

The baseline passed the frozen absolute quality gate.
The minimum relative improvement for future candidates remains 2%.
No quality gates were changed after official evaluation.

### MLflow tracking

- Tracking URI: https://dagshub.com/amarfarshoukh/EmissionLens.mlflow
- Experiment: EmissionLens-CO
- Run name: training-v1
- Run ID: dbe8cd647b0c41b890fbe49cfbea586a
- Training commit: 92fc8b9
- Run status: FINISHED
- Decision: baseline_approved
- Model artifact: models:/m-95ad56e8b33141098abc19d996d22506

### Initial champion registration

- Registered model: EmissionLens-CO
- Registered version: 1
- Alias: champion
- Approval status: approved
- Approval reason: baseline_approved
- Dataset version: v1
- Concrete model URI: models:/EmissionLens-CO/1

The registered artifact was loaded and tested before assigning
the champion alias. A separate Python process independently
resolved the alias and loaded version 1 successfully.

Smoke prediction: 3.2259578333333336 mg/m3.

### Model dependencies

- mlflow==3.18.0
- scikit-learn==1.5.2
- numpy==2.1.1
- pandas==2.2.3
- scipy==1.18.1
- cloudpickle==3.1.3

Only trusted model artifacts should be deserialized.

## CT and rollback integration - 2026-12-07

### Implementation

The existing model lifecycle implementation was connected to the shared
Render deployment helper without changing the frozen quality gates.

- `scripts/render_release.py`: shared model deployment adapter.
- `ml/ct_cli.py`: preparation-only and release execution modes.
- `ml/ct_release.py`: guarded promotion and failed-promotion recovery.
- `ml/rollback.py`: approved-version rollback.
- `scripts/rollback.py`: rollback execution and audit evidence.
- `.github/workflows/train.yml`: hosted continuous training.
- `.github/workflows/rollback.yml`: hosted rollback.

Model-only releases reuse the existing immutable Docker image.
CT, CD and rollback share the `production-model-and-deployment`
concurrency group.

Both manual workflows default to preparation-only mode.

### Integration history

| Pull request | Purpose | Result |
|---|---|---|
| #34 | Model release integration into dev | Merged |
| #35 | Promotion from dev to staging | Merged |
| #36 | Promotion from staging to main | Merged |

Integration commit: `b853a40`

Production release commit:
`f892f13fab5bf5d14458d41ef0b1842df3aac348`

### Automated verification

- 331 automated tests passed.
- 34 additional integration tests were introduced.
- Ruff passed.
- Scoped Bandit checks passed.
- Dependency consistency checks passed.
- Git whitespace checks passed.
- Hosted CI and staging verification passed.
- Production Deployment #10 completed successfully.

Automated tests cover successful promotion, champion retention,
candidate rejection, deployment failure, verification failure,
automatic recovery and standalone rollback.

## Production deployment evidence

- Application: https://emissionlens-ai.onrender.com
- Registered model: EmissionLens-CO
- Champion version: 1
- Production Deployment workflow: #10
- Deployment status: verified

Immutable application image:

`docker.io/zahraatar/emissionlens@sha256:d3f1288992d39ac0ef383ea69d4ed9f8b6df5eac26bc4401dcadc31fe1cebc33`

The deployed application resolved the approved MLflow champion
and returned a valid prediction from version 1.

Reference smoke prediction: 3.2259578333333336 mg/m3.

## Hosted continuous training - V1 retention

Continuous Training #1 executed from main in release mode.

| Property | Result |
|---|---|
| Dataset version | v1 |
| Validation | Passed |
| Retraining required | False |
| Retraining reason | champion_performance_acceptable |
| Champion before | 1 |
| Champion after | 1 |
| Decision | champion_retained |
| Live verified | True |
| Success | True |
| Duration | 1m 53s |

Audit run ID:
`8d4d18e92ede4f1ab3596a54cb10f067`

Decision artifact:
`ct-decision-v1-47856069588-1`

GitHub Actions evidence:
https://github.com/emissionlens/EmissionLens/actions/runs/47856069588

The existing champion was evaluated on the locked evaluation dataset.
Its performance remained acceptable, so no unnecessary training,
registration or model deployment was performed.

## Hosted continuous training - official V2 retraining

Continuous Training #2 executed from main in release mode.

### Dataset identity

- V2 training observations: 29,349.
- Locked evaluation observations: 7,384.
- Training DVC hash: `2590b8bce5f61b7190b9dc5c79e191ae`.
- Evaluation DVC hash: `575d3d7db1f07eed294d4980714f3eb9`.

### Official model comparison

Both models were evaluated on the same locked 2015 evaluation dataset.

| Metric | Champion V1 | Candidate V2 |
|---|---:|---:|
| RMSE | 1.5545943748414253 | 1.557269892335 |
| MAE | 0.9582909926191999 | 0.969292504613839 |
| R2 | 0.5161034221315782 | 0.5144363791110564 |

The candidate satisfied the absolute RMSE ceiling of 2.0,
but failed the minimum relative improvement requirement of 2%.

Its RMSE was approximately 0.17% worse than the champion.

### Execution decision

| Property | Result |
|---|---|
| Dataset version | v2 |
| Validation | Passed |
| Retraining required | True |
| Retraining reason | new_dataset_version |
| Candidate approved | False |
| Rejection reason | insufficient_improvement |
| Champion before | 1 |
| Champion after | 1 |
| Registered candidate version | None |
| Decision | candidate_rejected |
| Live verified | True |
| Success | True |
| Duration | 2m 35s |

Candidate training run:
`cce2111ccddb45ed841257fdf8e65a72`

Candidate logged model:
`models:/m-cb36da543c1a425c8a5b6fae4216e19c`

CT audit run:
`c6c36cb8300d4f589bdc8354375b69bb`

Decision artifact:
`ct-decision-v2-47856858059-1`

GitHub Actions evidence:
https://github.com/emissionlens/EmissionLens/actions/runs/47856858059

Candidate rejection represents successful operation of the quality
gates, not a workflow failure.

The original champion remained active. No production model version
was created for the rejected candidate, and no quality gates were relaxed.

## Controlled staging promotion and rollback

### Purpose and isolation

Because the official V2 candidate failed the frozen quality gates,
successful promotion and rollback were demonstrated in an isolated
local staging environment.

Synthetic observations were used exclusively for this demonstration.
Their metrics must not be interpreted as real UCI dataset performance.

A separate local MLflow server was selected after DagsHub rejected
creation of an additional experiment with HTTP 403.

| Component | Production | Controlled staging |
|---|---|---|
| Registry | DagsHub | Local MLflow 3.18.0 |
| Registered model | EmissionLens-CO | EmissionLens-CO-Staging-Demo |
| Experiment | EmissionLens-CO | EmissionLens-Staging-Demo |
| Application | Render | Local Docker |
| Dataset | Real UCI releases | Synthetic fixtures |

The staging application used the exact verified production Docker image.
The existing model loader, registry, promotion and rollback logic
were reused without modification.

Local Docker restart callbacks replaced Render deployment callbacks.
The production application and registry were not modified.

### Controlled dataset preparation

- Baseline: 100 training observations.
- Candidate: 1,200 training observations, including the baseline.
- Evaluation: 400 independent held-out observations.
- Synthetic target: CO = 0.5 + 0.05 * (AT + 15).
- Baseline temperature coverage: -5 to 10 degrees Celsius.
- Additional training and evaluation coverage: -10 to 45 degrees Celsius.
- Frozen ExtraTreesRegressor configuration preserved.
- Frozen RMSE ceiling and minimum improvement preserved.
- All fixtures validated and tracked using an isolated local DVC repository.

| Dataset | MD5 hash |
|---|---|
| v1.csv | 00941b1a64fbf1233d7da27dd768eda1 |
| v2.csv | 8daafe672709211d2a232c41e5e005a0 |
| eval_2015.csv | 0e6f264ba5059eafc3e1bfc9ab743692 |

The controlled fixtures were not uploaded to the official Azure DVC remote.

### Controlled model comparison

| Metric | Staging V1 | Staging V2 |
|---|---:|---:|
| RMSE | 0.8612673010536025 | 0.0010982628146279016 |
| MAE | 0.6236024678666093 | 0.0008240693880505942 |
| R2 | -0.12383290006434367 | 0.9999981725799633 |

Relative RMSE improvement: 99.87248293145643%.

The high improvement reflects the deliberately simple synthetic
target relationship and broader candidate training coverage.

Both models satisfied their applicable frozen quality gates.

Baseline run:
`4413bd2e1e9f4e5d8007a8cf4a28c5fe`

Candidate run:
`b99d66a2db094c3e88e6ee5c8f3750ca`

Training and demonstration code revision:
`ddcfda53fdeb744419cb9f3521e27f73807cee97`

### Successful promotion

The existing CT release implementation registered the approved
candidate as version 2, changed the staging champion alias and
restarted the application using the unchanged Docker image.

- Decision: candidate_promoted.
- Champion before: 1.
- Champion after: 2.
- Registered version: 2.
- Live verification: True.
- Success: True.
- Promotion audit run: `9cf3bc502752434c9d0c970ca25d6fe8`.

The staging frontend, readiness endpoint, model-info endpoint
and prediction endpoint confirmed the promoted version.

### Successful rollback

The existing rollback implementation validated the previously approved
version 1, restored the champion alias and restarted the application.

- Decision: rollback_verified.
- Champion before: 2.
- Target version: 1.
- Champion after: 1.
- Alias changed: True.
- Live verification: True.
- Success: True.
- Rollback audit run: `4efabfdeae204d5bbd3e2846edd5cae1`.

Both staging versions remained READY and approved after rollback.

### Live inference evidence

The same representative smoke input was used throughout verification.

| Stage | Loaded version | CO prediction (mg/m3) |
|---|---:|---:|
| Initial staging baseline | 1 | 1.5946449480780158 |
| After promotion | 2 | 1.592982226537762 |
| After rollback | 1 | 1.5946449480780158 |

The exact original prediction was restored following rollback.

### Production isolation verification

After the staging promotion and rollback demonstrations:

- Production champion remained version 1.
- Original source run remained `dbe8cd647b0c41b890fbe49cfbea586a`.
- Production smoke prediction remained 3.2259578333333336 mg/m3.
- No production alias changes were performed.

## Operational instructions

### Hosted continuous training

1. Open GitHub Actions and select Continuous Training.
2. Select Run workflow from main.
3. Select dataset version v1 or v2.
4. Select prepare-only for preparation without registry changes,
   or release for the complete guarded lifecycle.
5. Inspect the workflow summary and decision.json artifact.
6. Confirm the corresponding MLflow audit run.

Release mode must only be used for an authorized model lifecycle operation.

### Hosted rollback

1. Open GitHub Actions and select Rollback.
2. Select Run workflow from main.
3. Enter a previously approved concrete model version.
4. Provide the rollback justification.
5. Use prepare-only for target validation or release for actual rollback.
6. Inspect the decision artifact and verify the live model version.

Never assign an unapproved model directly to the champion alias.

### Independent production verification

Run:

```powershell
python -m scripts.verify_deploy --url https://emissionlens-ai.onrender.com --expect-version 1 --timeout 180
```

Version 1 is the expected production version at this documented checkpoint.
For future releases, use the independently confirmed expected version.

### Reopen the preserved staging demonstration

If the original staging containers and their storage remain available:

```powershell
docker start el-stage-mlflow
```

Confirm the local MLflow dashboard is available at
http://localhost:5001 before starting the staging application.

```powershell
docker start el-stage-app

python -m scripts.verify_deploy --url http://127.0.0.1:8001 --expect-version 1 --timeout 180
```

Staging application: http://localhost:8001.

For a new controlled demonstration, use the preserved synthetic fixtures,
their DVC pointers, a separate registry and the same frozen model policy.

Train through `track_training`, apply the existing retraining policy,
prepare the candidate evidence, execute `execute_release` with isolated
Docker callbacks, and restore the earlier version through `run_rollback`.

The existing staging registry and artifacts must not be overwritten merely
to repeat a demonstration.

### Preserved evidence

A separate local backup was created on 2026-12-07:

`EmissionLens-Staging-Evidence-2026-12-07`

The backup contains:

- Baseline training and registration evidence.
- Prepared candidate evidence.
- Promotion and rollback decision JSON files.
- Controlled CSV datasets and DVC pointers.
- Local MLflow SQLite database.
- Model artifacts, evaluation metrics and reference profiles.

The backup is stored outside the Git repository.
45 files were copied successfully with zero reported failures.

The official hosted CT decision artifacts are available separately
through the recorded GitHub Actions runs.

## Verification boundaries

- Official V2 retraining and candidate rejection were verified in production.
- Successful promotion and rollback were verified in isolated local staging.
- Automatic failed-promotion recovery was verified through automated tests.
- A real failed Render promotion was not deliberately induced.
- Actual Render model-only promotion and rollback remain unexercised
  because the official V2 candidate did not qualify for promotion.
- The DagsHub experiment-creation permission issue remains unresolved.
- Existing dependency and GitHub Actions deprecation warnings are nonblocking.
- Synthetic demonstration results are separate from official UCI results.

No frozen quality gates were weakened.

## Monitoring

See [Monitoring documentation](README_monitoring.md) for the independent
drift and delayed-label performance monitoring implementation.

Application-level monitoring integration is a separate remaining bonus task.
