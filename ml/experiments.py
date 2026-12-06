"""Compare regression baselines on the chronological v1 and v2 development splits."""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common.config import FEATURES, TARGET, YEAR_COL
from common.contract import validate_frame
from ml.data import VERSIONS
from ml.provenance import REVISION_DIR, verify_revision_file

RANDOM_SEED = 42


def load_development_split(version: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read a training release and reserve its last year for development validation."""
    if version not in ("v1", "v2"):
        raise ValueError(f"Unsupported development snapshot: {version}")
    path = REVISION_DIR / f"{version}.csv"
    verify_revision_file(path)
    frame = pd.read_csv(path, usecols=[*FEATURES, TARGET, YEAR_COL])
    errors = validate_frame(frame)["errors"]
    if errors:
        raise ValueError(f"{path}: {'; '.join(errors)}")

    years = VERSIONS[version]
    if set(frame[YEAR_COL]) != set(years):
        raise ValueError(f"{path}: expected source years {years}")
    return frame.loc[frame[YEAR_COL].isin(years[:-1])], frame.loc[frame[YEAR_COL] == years[-1]]


def development_models() -> dict:
    """Return fresh estimators with fixed, modest CPU budgets for each split."""
    return {
        "DummyRegressor": DummyRegressor(strategy="mean"),
        "Ridge + StandardScaler": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            learning_rate=0.1,
            max_iter=150,
            max_leaf_nodes=31,
            early_stopping=False,
            random_state=RANDOM_SEED,
        ),
        "ExtraTreesRegressor": ExtraTreesRegressor(
            n_estimators=100, min_samples_leaf=2, random_state=RANDOM_SEED, n_jobs=1
        ),
    }


def main() -> None:
    print(f"Development regression only | seed {RANDOM_SEED} | one CPU thread")
    print("Predictions are clipped at zero. RMSE and MAE are in mg/m³. Fit time is wall-clock seconds.")
    print()
    print("| Snapshot | Model | RMSE | MAE | R² | Fit (s) |")
    print("|---|---|---:|---:|---:|---:|")

    splits = []
    with threadpool_limits(limits=1):
        for version in ("v1", "v2"):
            train, validation = load_development_split(version)
            years = VERSIONS[version]
            train_years = str(years[0]) if len(years) == 2 else f"{years[0]}–{years[-2]}"
            splits.append(
                f"{version}: train {train_years} ({len(train):,}), "
                f"validate {years[-1]} ({len(validation):,})."
            )
            x_train, y_train = train[FEATURES], train[TARGET]
            x_validation, y_validation = validation[FEATURES], validation[TARGET]
            for name, model in development_models().items():
                start = perf_counter()
                model.fit(x_train, y_train)
                elapsed = perf_counter() - start
                prediction = np.maximum(model.predict(x_validation), 0.0)
                rmse = root_mean_squared_error(y_validation, prediction)
                mae = mean_absolute_error(y_validation, prediction)
                r2 = r2_score(y_validation, prediction)
                print(f"| {version} | {name} | {rmse:.4f} | {mae:.4f} | {r2:.4f} | {elapsed:.4f} |")

    print()
    print("\n".join(splits))


if __name__ == "__main__":
    main()
