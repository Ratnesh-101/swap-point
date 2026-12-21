# Swap Point — Cricsheet IPL Phase 1 Data Pipeline

Builds a cleaned, ball-by-ball IPL deliveries dataset from Cricsheet JSON data.

## Prerequisites

- Python 3.13 (required). Verify with `python --version` (Windows) or `python3 --version` (Linux).

## Setup

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Linux (bash)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Download and extract the data

Download `ipl_json.zip` and extract the match JSON files into `data/raw`.

### Windows (PowerShell)

```powershell
mkdir -Force data\raw
Invoke-WebRequest -Uri https://cricsheet.org/downloads/ipl_json.zip -OutFile data\raw\ipl_json.zip
python -m zipfile -e data\raw\ipl_json.zip data\raw
```

### Linux (bash)

```bash
mkdir -p data/raw
curl -L -o data/raw/ipl_json.zip https://cricsheet.org/downloads/ipl_json.zip
python -m zipfile -e data/raw/ipl_json.zip data/raw
```

## Build the dataset

```bash
python -m swappoint.build
```

Expected output, written to `data/processed/deliveries.csv.gz`:

```text
1185 included, 58 excluded, 137887 rows
```

## Run the tests

```bash
python -m pytest -q
```

All tests should pass.

## Print matches

```bash
python -m swappoint.print_matches
```

## Data source and license

Data source: [Cricsheet](https://cricsheet.org/), licensed under the
[ODC Attribution License](https://opendatacommons.org/licenses/by/1-0/).

> Contains information from Cricsheet which is made available under the ODC Attribution License.
