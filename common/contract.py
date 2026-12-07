"""Data contract used by dataset preparation and release validation."""
import numpy as np
import pandas as pd

from common.config import CO_MAX_PLAUSIBLE, FEATURES, RANGES, TARGET


def validate_frame(df: pd.DataFrame, require_target: bool = True) -> dict:
    """Return {"errors": [...], "warnings": [...]}. Errors must stop the pipeline."""
    errors: list[str] = []
    warnings: list[str] = []
    cols = FEATURES + ([TARGET] if require_target else [])

    missing = [c for c in cols if c not in df.columns]
    if missing:
        return {"errors": [f"missing columns: {missing}"], "warnings": []}
    if len(df) == 0:
        return {"errors": ["empty dataframe"], "warnings": []}

    for c in cols:
        if not pd.api.types.is_numeric_dtype(df[c]):
            errors.append(f"{c}: not numeric")
            continue
        if not np.isfinite(df[c].to_numpy(dtype=float)).all():
            errors.append(f"{c}: contains NaN/inf")
            continue
        if c in RANGES:
            lo, hi = RANGES[c]
            bad = int(((df[c] < lo) | (df[c] > hi)).sum())
            if bad:
                errors.append(f"{c}: {bad} values outside plausible range [{lo}, {hi}]")

    if require_target and TARGET in df.columns and pd.api.types.is_numeric_dtype(df[TARGET]):
        if (df[TARGET] < 0).any():
            errors.append("CO: negative labels")
        if (df[TARGET] > CO_MAX_PLAUSIBLE).any():
            errors.append(f"CO: labels above {CO_MAX_PLAUSIBLE}")

    # Audits: reported, never silently fixed
    if pd.api.types.is_numeric_dtype(df["AH"]) and (df["AH"] > 100).any():
        warnings.append(f"AH: {int((df['AH'] > 100).sum())} rows above 100 % humidity (kept)")
    if pd.api.types.is_numeric_dtype(df["AP"]) and not (900 <= df["AP"].median() <= 1100):
        warnings.append("AP: median outside 900-1100 - check pressure units")
    dups = int(df.duplicated().sum())
    if dups:
        warnings.append(f"{dups} duplicated rows (kept)")
    return {"errors": errors, "warnings": warnings}
