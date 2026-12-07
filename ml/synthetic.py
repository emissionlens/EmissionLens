"""Synthetic data and a tiny deterministic model for data tests and CI smoke checks."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common.config import FEATURES, RANGES, TARGET


def synthetic_frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {}
    for f in FEATURES:
        lo, hi = RANGES[f]
        mid, span = (lo + hi) / 2, (hi - lo) / 6  # keep well inside the plausible range
        data[f] = rng.normal(mid, span / 2, n).clip(lo + 1e-6, hi - 1e-6)
    df = pd.DataFrame(data)
    z = (df - df.mean()) / df.std()
    df[TARGET] = (2.5 - 0.8 * z["TIT"] + 0.3 * z["CDP"] + rng.normal(0, 0.2, n)).clip(0)
    return df


def build_test_model(out_dir: str | Path, version: str = "test-1", seed: int = 0) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = synthetic_frame(seed=seed)
    model = make_pipeline(StandardScaler(), Ridge()).fit(df[FEATURES], df[TARGET])
    joblib.dump(model, out / "model.joblib")
    (out / "model-meta.json").write_text(json.dumps(
        {"name": "emissionlens-co", "version": version, "dataset_version": "synthetic"}))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="testmodel")
    ap.add_argument("--version", default="test-1")
    a = ap.parse_args()
    print(build_test_model(a.out, a.version))
