# Swap Point - Phase 1

## What it is
Phase 1 data pipeline parsing Cricsheet IPL JSON v1.3.0 into `data/processed/deliveries.csv.gz`.

## How to reproduce
1. Download the dataset:
   ```bash
   # Download and extract into data/raw/
   # URL: https://cricsheet.org/downloads/ipl_json.zip
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the build process:
   ```bash
   python -m swappoint.build
   ```
4. Run tests:
   ```bash
   python -m pytest -q
   ```
5. Print matches:
   ```bash
   python -m swappoint.print_matches
   ```

## Licence
Cricsheet data under ODC-By 1.0.
