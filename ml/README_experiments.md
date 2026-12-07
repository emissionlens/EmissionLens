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

Baseline training, MLflow run identifiers, registered model versions, candidate comparisons, promotion decisions and rollback evidence will be recorded here as implementation progresses.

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

### Remaining integration work

- Align training, CI and production dependencies.
- Implement reusable registry operations.
- Integrate the approved model with the deployed application.
- Implement automated continuous training and rollback.
- Demonstrate actual V2 retraining and live version verification.

Initial champion registration and independent model retrieval
are verified. Live application deployment is not yet verified.
