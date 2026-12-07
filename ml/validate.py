"""Validate the bytes, schema and chronological split of a released snapshot."""
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import pandas as pd

from common.config import FEATURES, OTHER_TARGET, TARGET, YEAR_COL
from common.contract import validate_frame
from ml.data import EVAL_YEAR, PROCESSED, VERSIONS, load_raw

# Per-file MD5 values for the original directory-tracked release on f99cf39.
# dvc.lock records the enclosing data/processed directory digest.
RELEASE_MD5 = {
    "v1.csv": "6e16becf204be5cb37ececdd74dc06d9",
    "v2.csv": "2a3e3090c425c67b5846b74a2bdfbd8e",
    f"eval_{EVAL_YEAR}.csv": "5910bf47de8bac0ba91caacd35c3e38a",
}
RELEASE_COLUMNS = [*FEATURES, TARGET, OTHER_TARGET, YEAR_COL]


def parse_released_bytes(name: str, contents: bytes) -> pd.DataFrame:
    expected = RELEASE_MD5[name]
    actual = hashlib.md5(contents, usedforsecurity=False).hexdigest()
    if actual != expected:
        raise ValueError(f"release checksum mismatch: expected {expected}, got {actual}")
    return pd.read_csv(io.BytesIO(contents))


def validate_release(version: str, processed: Path, raw_dir: Path | None = None) -> dict:
    snapshots = (
        ("train", f"{version}.csv", VERSIONS[version]),
        ("eval", f"eval_{EVAL_YEAR}.csv", (EVAL_YEAR,)),
    )
    problems: list[str] = []
    warnings: list[str] = []
    verified: dict[str, bytes] = {}
    for label, name, years in snapshots:
        try:
            contents = (processed / name).read_bytes()
            frame = parse_released_bytes(name, contents)
        except (OSError, ValueError) as error:
            problems.append(f"{name}: {error}")
            continue
        verified[name] = contents
        if list(frame.columns) != RELEASE_COLUMNS:
            problems.append(f"{label}: columns do not match the released schema")
        if YEAR_COL not in frame or not pd.api.types.is_integer_dtype(frame[YEAR_COL]):
            problems.append(f"{label}: year must be an integer column")
        elif set(frame[YEAR_COL]) != set(years):
            problems.append(f"{label}: expected years {list(years)}")
        boolean = [
            column for column in FEATURES + [TARGET]
            if column in frame and pd.api.types.is_bool_dtype(frame[column])
        ]
        if boolean:
            problems.append(f"{label}: boolean values in numeric columns {boolean}")
        result = validate_frame(frame)
        problems.extend(f"{label}: {error}" for error in result["errors"])
        warnings.extend(f"{label}: {warning}" for warning in result["warnings"])

    if raw_dir is not None and not problems:
        try:
            raw = load_raw(raw_dir)
            for _, name, years in snapshots:
                # The original file order maps each output row to a 1-based source data row.
                source = raw.loc[raw[YEAR_COL].isin(years), RELEASE_COLUMNS]
                expected = source.to_csv(index=False, lineterminator="\n").encode("utf-8")
                if verified[name] != expected:
                    problems.append(f"{name}: values or row order differ from the original source rows")
        except (OSError, KeyError, ValueError) as error:
            problems.append(f"source rows: {error}")

    return {
        "dataset_version": version,
        "verified_files": list(verified),
        "source_rows_verified": raw_dir is not None and not problems,
        "warnings": warnings,
        "problems": problems,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-version", required=True, choices=sorted(VERSIONS))
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED)
    parser.add_argument("--raw-dir", type=Path, help="also verify the original source rows and order")
    args = parser.parse_args()
    result = validate_release(args.dataset_version, args.processed_dir, args.raw_dir)
    print(json.dumps(result))
    return int(bool(result["problems"]))


if __name__ == "__main__":
    sys.exit(main())
