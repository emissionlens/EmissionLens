"""Create or independently verify the row-provenance revision of the UCI release."""
import argparse
from pathlib import Path

from common.config import YEAR_COL
from ml.data import EVAL_YEAR, PROCESSED, RAW, VERSIONS
from ml.validate import RELEASE_MD5, parse_released_bytes, validate_release

REVISION_DIR = Path("data/releases/row-provenance-v1")
SOURCE_ROW = b"source_row"


def with_source_rows(name: str, contents: bytes) -> bytes:
    frame = parse_released_bytes(name, contents)
    # Legacy bytes were reproduced in raw file order. Within each source year,
    # count CSV data rows from 1, independently of identical measurement values.
    positions = frame.groupby(YEAR_COL, sort=False).cumcount() + 1
    header, *rows = contents.splitlines()
    lines = [header + b"," + SOURCE_ROW]
    lines.extend(
        row + b"," + str(position).encode("ascii")
        for row, position in zip(rows, positions, strict=True)
    )
    return b"\n".join(lines) + b"\n"


def build_revision(raw: Path, processed: Path, output: Path) -> None:
    destinations = {name: output / name for name in RELEASE_MD5}
    if any(path.exists() for path in destinations.values()):
        raise FileExistsError(f"{output}: a release CSV already exists. Choose a new output directory.")
    for version in VERSIONS:
        result = validate_release(version, processed, raw)
        if result["problems"]:
            raise ValueError(f"{version}: {result['problems']}")
    revised = {
        name: with_source_rows(name, (processed / name).read_bytes())
        for name in destinations
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, path in destinations.items():
        with path.open("xb") as stream:
            stream.write(revised[name])


def verify_revision_file(path: Path) -> None:
    contents = path.read_bytes()
    lines = contents.splitlines()
    suffix = b"," + SOURCE_ROW
    if not lines or not lines[0].endswith(suffix):
        raise ValueError(f"{path.name}: missing source_row column")
    header, *rows = lines
    original = b"\n".join([header.removesuffix(suffix), *(row.rsplit(b",", 1)[0] for row in rows)])
    expected = with_source_rows(path.name, original + b"\n")
    if contents != expected:
        raise ValueError(f"{path.name}: source row positions or CSV serialization differ from release")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED)
    parser.add_argument("--output-dir", type=Path, default=REVISION_DIR)
    parser.add_argument("--verify", action="store_true", help="check a pulled revision without raw files")
    parser.add_argument("--dataset-version", choices=sorted(VERSIONS), help="check one training split plus evaluation")
    args = parser.parse_args()
    if args.dataset_version and not args.verify:
        parser.error("--dataset-version requires --verify")
    try:
        if args.verify:
            names = list(RELEASE_MD5)
            if args.dataset_version:
                names = [f"{args.dataset_version}.csv", f"eval_{EVAL_YEAR}.csv"]
            for name in names:
                verify_revision_file(args.output_dir / name)
                print(f"Verified {name}: original release bytes and source row positions")
        else:
            build_revision(args.raw_dir, args.processed_dir, args.output_dir)
            print(f"Wrote provenance-enabled CSVs to {args.output_dir}")
    except (OSError, ValueError) as error:
        print(f"FAIL: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
