import hashlib
import json

import pandas as pd
import pytest

from common.config import OTHER_TARGET, TARGET, YEAR_COL
from common.contract import validate_frame
from ml import audit_data, provenance, validate
from ml.data import EVAL_YEAR, VERSIONS
from ml.synthetic import synthetic_frame


def test_contract_accepts_good_frame():
    assert validate_frame(synthetic_frame(50))["errors"] == []


@pytest.mark.parametrize(
    ("column", "value", "error"),
    [
        ("AT", float("nan"), "NaN/inf"),
        ("TIT", float("inf"), "NaN/inf"),
        ("AT", 500.0, "outside plausible range"),
        (TARGET, -1.0, "negative labels"),
    ],
)
def test_contract_rejects_invalid_values(column, value, error):
    frame = synthetic_frame(50)
    frame.loc[0, column] = value
    assert any(error in item for item in validate_frame(frame)["errors"])


@pytest.mark.parametrize("column", ["AH", "AP"])
def test_contract_reports_nonnumeric_values(column):
    frame = synthetic_frame(50)
    frame[column] = "invalid"
    assert validate_frame(frame)["errors"] == [f"{column}: not numeric"]


def test_contract_rejects_missing_column():
    assert validate_frame(synthetic_frame(50).drop(columns=["TIT"]))["errors"] == [
        "missing columns: ['TIT']"
    ]


def test_contract_audits_humidity_without_changing_it():
    frame = synthetic_frame(50)
    frame.loc[0, "AH"] = 101
    result = validate_frame(frame)
    assert not result["errors"]
    assert any("humidity" in warning for warning in result["warnings"])
    assert frame.loc[0, "AH"] == 101


def csv_write(frame, path):
    frame.to_csv(path, index=False, lineterminator="\n")


def pin_fixture(path, monkeypatch):
    digest = hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
    monkeypatch.setitem(validate.RELEASE_MD5, path.name, digest)


@pytest.fixture
def release(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    processed = tmp_path / "processed"
    raw.mkdir()
    processed.mkdir()
    for year in (*VERSIONS["v2"], EVAL_YEAR):
        frame = synthetic_frame(6, seed=year)
        frame[OTHER_TARGET] = 45.0
        csv_write(frame, raw / f"gt_{year}.csv")
    for name, years in {**VERSIONS, f"eval_{EVAL_YEAR}": (EVAL_YEAR,)}.items():
        # For these fixtures, prepare the CSVs from the on-disk source records.
        frames = [
            pd.read_csv(raw / f"gt_{year}.csv").assign(**{YEAR_COL: year}) for year in years
        ]
        path = processed / f"{name}.csv"
        csv_write(pd.concat(frames, ignore_index=True), path)
        pin_fixture(path, monkeypatch)
    return raw, processed


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_validate_released_csv_and_original_row_order(release, version):
    raw, processed = release
    result = validate.validate_release(version, processed, raw)
    assert not result["problems"]
    assert result["verified_files"] == [f"{version}.csv", f"eval_{EVAL_YEAR}.csv"]
    assert result["source_rows_verified"]


@pytest.mark.parametrize("name", ["v1.csv", "eval_2015.csv"])
def test_hash_rejects_changed_values_with_original_schema_and_years(release, name):
    _, processed = release
    path = processed / name
    frame = pd.read_csv(path)
    frame.loc[0, TARGET] += 1.0
    csv_write(frame, path)
    assert f"{name}: release checksum mismatch" in validate.validate_release(
        "v1", processed
    )["problems"][0]


@pytest.mark.parametrize(
    ("name", "column", "value", "error"),
    [
        ("v1.csv", YEAR_COL, 2015, "expected years [2011, 2012]"),
        ("v2.csv", YEAR_COL, 2012, "expected years [2011, 2012, 2013, 2014]"),
        ("eval_2015.csv", YEAR_COL, 2014, "expected years [2015]"),
        ("eval_2015.csv", YEAR_COL, None, "year must be an integer column"),
        ("v1.csv", TARGET, -1.0, "negative labels"),
        ("v1.csv", "AT", True, "boolean values in numeric columns"),
    ],
)
def test_invalid_content_rejected_even_if_bytes_match_pin(
    release, monkeypatch, name, column, value, error
):
    _, processed = release
    path = processed / name
    csv_write(pd.read_csv(path).assign(**{column: value}), path)
    pin_fixture(path, monkeypatch)
    version = "v2" if name == "v2.csv" else "v1"
    assert any(error in item for item in validate.validate_release(version, processed)["problems"])


def test_reordered_rows_rejected_even_if_bytes_match_pin(release, monkeypatch):
    raw, processed = release
    path = processed / "v1.csv"
    frame = pd.read_csv(path)
    csv_write(frame.iloc[[1, 0, *range(2, len(frame))]], path)
    pin_fixture(path, monkeypatch)
    result = validate.validate_release("v1", processed, raw)
    assert not result["source_rows_verified"]
    assert result["problems"] == ["v1.csv: values or row order differ from the original source rows"]


def test_missing_snapshot_fails_cli(release, monkeypatch, capsys):
    _, processed = release
    monkeypatch.setattr("sys.argv", [
        "ml.validate", "--dataset-version", "v1", "--processed-dir", str(processed / "missing")
    ])
    assert validate.main() == 1
    assert len(json.loads(capsys.readouterr().out)["problems"]) == 2


def test_audit_keeps_duplicate_measurements_and_reports_ranges(release):
    raw, _ = release
    path = raw / "gt_2011.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "AH"] = 101
    csv_write(pd.concat([frame, frame.iloc[:1]], ignore_index=True), path)
    before = path.read_bytes()
    result = audit_data.audit_file(path)
    assert not result["errors"]
    assert result["rows"] == 7 and result["duplicate_rows"] == 1
    assert result["humidity_above_100"] == 2
    assert result["columns"]["AH"]["max"] == 101
    assert path.read_bytes() == before


def test_audit_reports_malformed_fields_from_csv(release):
    raw, _ = release
    path = raw / "gt_2012.csv"
    frame = pd.read_csv(path)
    frame["AP"] = "invalid"
    frame.loc[0, "AT"] = float("inf")
    frame.loc[1, "AH"] = float("nan")
    frame.loc[2, TARGET] = -1.0
    csv_write(frame, path)
    result = audit_data.audit_file(path)
    assert result["columns"]["AP"]["nonnumeric"] == len(frame)
    assert result["columns"]["AT"]["nonfinite"] == 1
    assert result["columns"]["AH"]["missing"] == 1
    assert result["negative_co"] == 1
    assert result["errors"]


def test_parallel_revision_keeps_legacy_bytes_and_has_separate_identity_by_year(release, tmp_path):
    raw, processed = release
    output = tmp_path / "revision"
    before = {p.name: p.read_bytes() for p in processed.iterdir()}
    provenance.build_revision(raw, processed, output)
    for name, contents in before.items():
        path = output / name
        provenance.verify_revision_file(path)
        assert (processed / name).read_bytes() == contents
        frame = pd.read_csv(path)
        assert not frame.duplicated(subset=[YEAR_COL, "source_row"]).any()
        assert list(frame.groupby(YEAR_COL)["source_row"].min()) == [1] * frame[YEAR_COL].nunique()
    with pytest.raises(FileExistsError, match="already exists"):
        provenance.build_revision(raw, processed, output)


def test_parallel_revision_rejects_duplicate_source_identity(release, tmp_path):
    raw, processed = release
    output = tmp_path / "revision"
    provenance.build_revision(raw, processed, output)
    path = output / "v1.csv"
    lines = path.read_bytes().splitlines(keepends=True)
    lines[2] = lines[2].rsplit(b",", 1)[0] + b",1\n"
    path.write_bytes(b"".join(lines))
    with pytest.raises(ValueError, match="source row positions"):
        provenance.verify_revision_file(path)


def test_parallel_revision_checks_source_before_writing_files(release, tmp_path):
    raw, processed = release
    output = tmp_path / "revision"
    source = raw / "gt_2011.csv"
    frame = pd.read_csv(source)
    frame.loc[0, TARGET] += 1.0
    csv_write(frame, source)
    with pytest.raises(ValueError, match="original source rows"):
        provenance.build_revision(raw, processed, output)
    assert not output.exists()
