"""Report per-file data quality without changing raw files or released snapshots."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import FEATURES, OTHER_TARGET, TARGET
from common.contract import validate_frame
from ml.data import EVAL_YEAR, RAW, VERSIONS


def column_stats(series: pd.Series) -> dict:
    values = pd.to_numeric(series, errors="coerce")
    finite = values[np.isfinite(values)]
    return {
        "dtype": str(series.dtype),
        "missing": int(series.isna().sum()),
        "nonnumeric": int((series.notna() & values.isna()).sum()),
        "nonfinite": int((values.notna() & ~np.isfinite(values)).sum()),
        "min": float(finite.min()) if len(finite) else None,
        "max": float(finite.max()) if len(finite) else None,
    }


def audit_file(path: Path) -> dict:
    frame = pd.read_csv(path)
    expected = {*FEATURES, TARGET, OTHER_TARGET}
    fields = {column: column_stats(frame[column]) for column in frame}
    errors = validate_frame(frame)["errors"]
    if set(frame.columns) != expected:
        errors.append(f"expected exactly these columns: {sorted(expected)}")
    for column, stats in fields.items():
        if (
            stats["missing"] or stats["nonnumeric"] or stats["nonfinite"]
            or pd.api.types.is_bool_dtype(frame[column])
        ):
            errors.append(f"{column}: expected finite numeric data")
    co = pd.to_numeric(frame[TARGET], errors="coerce") if TARGET in frame else pd.Series(dtype=float)
    ah = pd.to_numeric(frame["AH"], errors="coerce") if "AH" in frame else pd.Series(dtype=float)
    return {
        "rows": len(frame),
        "columns": fields,
        "duplicate_rows": int(frame.duplicated().sum()),
        "negative_co": int((co < 0).sum()),
        "humidity_above_100": int((ah > 100).sum()),
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    args = parser.parse_args()
    reports = {}
    for year in (*VERSIONS["v2"], EVAL_YEAR):
        path = args.raw_dir / f"gt_{year}.csv"
        try:
            reports[year] = {"file": path.name, **audit_file(path)}
        except (OSError, ValueError) as error:
            reports[year] = {"file": path.name, "errors": [str(error)]}
    print(json.dumps(reports, indent=2, allow_nan=False))
    return int(any(report["errors"] for report in reports.values()))


if __name__ == "__main__":
    raise SystemExit(main())
