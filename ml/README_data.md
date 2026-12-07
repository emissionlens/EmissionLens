# Data Documentation

## 1. Dataset source

- **Source:** UCI Machine Learning Repository, [Gas Turbine CO and NOx Emission Data Set](https://doi.org/10.24432/C5WC95), dataset 551.
- **License:** CC BY 4.0.
- **Content:** 36,733 hourly aggregates from one gas turbine, covering 2011–2015.
- **Raw files:** Five CSV files, `gt_2011.csv` through `gt_2015.csv`.
- **Features:** Nine gas-turbine sensor measurements.
- **Targets:** CO and NOx emissions.

The dataset is used for academic machine-learning experimentation. Results should not be interpreted as certified emissions measurements.

## 2. Features and targets

Use these nine features in order. The unit labels follow the [UCI variable descriptions](https://archive.ics.uci.edu/dataset/551/gas%2Bturbine%2Bco%2Band%2Bnox%2Bemission%2Bdata%2Bset). The validation bounds are the project contract in `common/config.py`.

| Feature | Measurement | UCI unit | Validation bounds |
|---|---|---|---|
| AT | Ambient temperature | °C | −15 to 55 |
| AP | Ambient pressure | mbar | 950 to 1060 |
| AH | Ambient humidity | % | 0 to 110 |
| AFDP | Air filter difference pressure | mbar | 0 to 15 |
| GTEP | Gas turbine exhaust pressure | mbar | 10 to 50 |
| TIT | Turbine inlet temperature | °C | 900 to 1200 |
| TAT | Turbine after temperature | °C | 450 to 650 |
| TEY | Turbine energy yield | MWh | 80 to 220 |
| CDP | Compressor discharge pressure | mbar | 5 to 25 |

`CO` is the target and `NOX` is the secondary pollutant column, both in mg/m³. Exclude both from the input features. Legacy snapshots carry `year` as metadata. The parallel revision adds `source_row`, which is also metadata.

## 3. Dataset versions

| Version | Years | Purpose |
|---|---|---|
| v1 | 2011–2012 | Initial training baseline |
| v2 | 2011–2014 | Expanded training dataset |
| eval_2015 | 2015 | Held-out evaluation dataset |

The 2015 evaluation snapshot is kept separate from model fitting and development validation.

Use chronological development splits within the selected training version. Keep the held-out 2015 rows separate until final evaluation.

## 4. Data pipeline and reproducibility

Dataset preparation is defined in the root `dvc.yaml` file.

The pipeline contains two stages:

1. **download:** runs `scripts/download_data.py` to download and extract the original UCI CSV files into `data/raw`.
2. **prepare:** runs `python -m ml.prepare_data` to validate and prepare the versioned datasets in `data/processed`.

DVC tracks the original pipeline dependencies and outputs in `dvc.lock`. The `data/processed` output contains `v1.csv`, `v2.csv`, `eval_2015.csv` and `audit.json`. All three snapshots are identified together by directory hash `991154d6da67b6ead799c30a964c5a51.dir` in `dvc.lock` on the pre-cleanup `dev` commit `f99cf39bee69e3d1fe02b2fca0f92d5833be1f9d`. The raw UCI snapshot is `a540aa78d7e6d45d8b7fe4086b393b03.dir`. The parallel revision preserves these paths and digests.

| Processed file | MD5 from the Linux reproduction |
|---|---|
| `v1.csv` | `6e16becf204be5cb37ececdd74dc06d9` |
| `v2.csv` | `2a3e3090c425c67b5846b74a2bdfbd8e` |
| `eval_2015.csv` | `5910bf47de8bac0ba91caacd35c3e38a` |

The dataset contents are stored in Azure Blob Storage through the configured DVC remote instead of being committed directly to Git.

### DVC remote

The configured remote is:

```text
azure://dvc/emissionlens-data
```

Its configuration is stored in `.dvc/config`:

- Storage account: `wut2026`
- Container: `dvc`
- Remote directory: `emissionlens-data`

Authentication is supplied through the `AZURE_STORAGE_SAS_TOKEN` environment variable.

### Retrieve the datasets

Use a clean checkout of a reviewed commit. For the current shared branch:

```bash
git clone https://github.com/ZahraaTarhini/EmissionLens.git
cd EmissionLens
git switch dev
git pull --ff-only origin dev
git rev-parse HEAD
```

Install the required data preparation and Azure DVC packages:

```bash
python -m pip install -r requirements-ml.txt
```

Obtain a short-lived, HTTPS-only read/list SAS for the configured container from the Azure owner. The upload workflow uses a separate write-capable credential. Enter the SAS directly in your local shell prompt.

Windows PowerShell:

```powershell
$env:AZURE_STORAGE_SAS_TOKEN = [System.Net.NetworkCredential]::new('', (Read-Host 'Read/list SAS' -AsSecureString)).Password
```

Linux or macOS:

```bash
read -r -s -p 'Read/list SAS: ' AZURE_STORAGE_SAS_TOKEN
export AZURE_STORAGE_SAS_TOKEN
```

Pull the original release bundle explicitly:

```bash
dvc pull data/processed
python -m ml.validate --dataset-version v1
python -m ml.validate --dataset-version v2
```

To compare the original bundle with the remote while authorized:

```bash
dvc status -c data/processed
```

Record the checkout SHA, both successful validator results, and the directory MD5. The validator checks the selected training file and the fixed evaluation file against their original per-file MD5s before parsing. A pull of only `data/processed` leaves `source_rows_verified` false because no raw files were supplied. Success is exit status 0 with an empty `problems` array. Keep credentials out of the record. Clear the token when finished with `Remove-Item Env:AZURE_STORAGE_SAS_TOKEN` in PowerShell or `unset AZURE_STORAGE_SAS_TOKEN` in Bash.

### Reproduce and audit the original pipeline

Use a disposable Linux checkout, including a WSL checkout made with Linux Git. The original release uses LF CSV serialization. Native Windows reproduction may write different bytes, so use DVC pull to verify those released bytes on Windows.

```bash
dvc repro
python -m ml.audit_data
python -m ml.validate --dataset-version v1 --raw-dir data/raw
python -m ml.validate --dataset-version v2 --raw-dir data/raw
git diff --exit-code -- dvc.lock
```

The audit reports each source filename, rows, columns, inferred types, missing, nonnumeric and nonfinite counts, finite ranges, duplicated measurements, negative CO and humidity warnings. The optional `--raw-dir` validation checks the values and row order against the original yearly files. These commands read the data after reproduction and leave the original audit output unchanged.

### Parallel row-provenance revision

The revision lives at `data/releases/row-provenance-v1/`. Its three DVC pointers are `v1.csv.dvc`, `v2.csv.dvc`, and `eval_2015.csv.dvc`. Each CSV preserves the legacy fields, values, and ordering and appends `source_row`. Source identity is the pair `(year, source_row)`. The row number starts at 1 after the header in `data/raw/gt_<year>.csv`. Identical measurement rows retain distinct source identities.

| Pointer | Rows | DVC MD5 |
|---|---:|---|
| `v1.csv.dvc` | 15,039 | `de994c043605a0cef70292e3ee3b7319` |
| `v2.csv.dvc` | 29,349 | `2590b8bce5f61b7190b9dc5c79e191ae` |
| `eval_2015.csv.dvc` | 7,384 | `575d3d7db1f07eed294d4980714f3eb9` |

After reproducing and validating the original release in a Linux checkout, generate the revision and verify it:

```bash
python -m ml.provenance
python -m ml.provenance --verify
```

The generator refuses to overwrite existing CSVs. Use `--output-dir` with a fresh directory for an independent reproduction. The verifier reconstructs the exact original CSV bytes from the parallel files, checks their pinned MD5s, and checks the exact source positions. It can also verify a selected training file and evaluation file without the raw files.

The parallel objects were verified locally and await a separate authorized upload. The automatic dataset workflow uploads only the original outputs. Once publication is authorized, a maintainer with write access can use:

```bash
dvc push data/releases/row-provenance-v1/v1.csv.dvc data/releases/row-provenance-v1/v2.csv.dvc data/releases/row-provenance-v1/eval_2015.csv.dvc
```

After publication, retrieve one training revision plus evaluation from a checkout that contains the pointers. For v1:

```bash
dvc pull data/releases/row-provenance-v1/v1.csv.dvc data/releases/row-provenance-v1/eval_2015.csv.dvc
python -m ml.provenance --verify --dataset-version v1
```

For v2:

```bash
dvc pull data/releases/row-provenance-v1/v2.csv.dvc data/releases/row-provenance-v1/eval_2015.csv.dvc
python -m ml.provenance --verify --dataset-version v2
```

## 5. Dataset audit results

The audit information is generated during dataset preparation and stored in:

```text
data/processed/audit.json
```

### Overall dataset

| Audit item | Result |
|---|---:|
| Total observations | 36,733 |
| Missing values | 0 |
| Duplicate rows | 7 |
| Humidity values above 100% | 478 |
| Atmospheric pressure (AP) minimum | 985.85 |
| Atmospheric pressure (AP) maximum | 1036.6 |

### Per-file observations

The read-only audit found zero missing, nonnumeric or nonfinite values and zero negative CO labels in every source file. Its full JSON output includes each column's inferred type and observed range.

| File | Rows | Duplicate measurements | Humidity above 100% |
|---|---:|---:|---:|
| `gt_2011.csv` | 7,411 | 0 | 83 |
| `gt_2012.csv` | 7,628 | 0 | 150 |
| `gt_2013.csv` | 7,152 | 0 | 147 |
| `gt_2014.csv` | 7,158 | 7 | 98 |
| `gt_2015.csv` | 7,384 | 0 | 0 |
| **Total** | **36,733** | **7** | **478** |

### Snapshot validation

| Snapshot | Rows | Validation errors | Warnings |
|---|---:|---:|---|
| v1 | 15,039 | 0 | 233 humidity observations above 100% |
| v2 | 29,349 | 0 | 478 humidity observations above 100%; 7 duplicated rows |
| eval_2015 | 7,384 | 0 | None |

All three snapshots passed the data contract with zero validation errors.

### Data-quality observations

Humidity observations above 100% and duplicated rows were retained and flagged by the audit rather than automatically removed.

UCI labels AP, AFDP, GTEP, and CDP in mbar. The observed ranges are 985.85–1036.6 for AP, 2.0874–7.6106 for AFDP, 17.698–40.716 for GTEP, and 9.8518–15.159 for CDP. The AP range is consistent with ambient pressure in mbar. The published GTEP and CDP scales are ambiguous from these data alone. The preparation retains the source values and labels without a conversion. Resolve the sensor-unit question with the data provider before making a physical interpretation or conversion.

The 2015 evaluation snapshot remains separate from training and development validation.

## 6. Handoff to experiments

After pulling or preparing the data, run:

```bash
python -m ml.validate --dataset-version v1
python -m ml.validate --dataset-version v2
```

Use the nine features in their documented order. Keep CO, NOx and `year` out of the predictor inputs. Fit preprocessing and select model configurations and gates using training years only. Person B will compare the candidate and champion on the same locked evaluation rows and record evidence in [README_experiments.md](README_experiments.md).

Treat `source_row` as metadata for the parallel revision. For traceability, record the checked-out Git SHA, the digest of the chosen snapshot, and the `(year, source_row)` pair when referring to an example. Keep approved development examples separate from the held-out set.

Development example: the first data row of UCI dataset 551's `gt_2011.csv`, included in both training versions. This feature-only example uses source identity `(2011, 1)` and contains no pollutant labels.

```json
{"AT":4.5878,"AP":1018.7,"AH":83.675,"AFDP":3.5758,"GTEP":23.979,"TIT":1086.2,"TAT":549.83,"TEY":134.67,"CDP":11.898}
```

## 7. Data security and versioning

- Raw and processed datasets are stored using DVC and Azure Blob Storage.
- DVC metadata and pipeline definitions are version-controlled in Git.
- Azure credentials are supplied through environment variables.
- The SAS token must never be committed to Git or included in documentation.
- Dataset changes should follow the project's feature-branch and pull-request workflow.
