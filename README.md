# Swap Point

Builds a cleaned, ball-by-ball IPL deliveries dataset from Cricsheet JSON data, and uses it to study one in-match decision in IPL T20 chases: retiring a slow, set batter at the cost of a wicket. See the Problem, Finding, Method, and Validation sections below.

## Problem

In an IPL T20 chase, a batter can become set at the crease while scoring slowly. This project evaluates a single in-match decision: at the start of an over between the 11th and the 19th, should the chasing side retire that batter — accepting the loss of a wicket — and send in a fresh batter? The question is whether the swap improves the chasing team's win probability. This is an evaluation of a policy on observational data; it is not a claim that any team should have made, or did make, this decision.

## Finding

Finding: pending the gate run.

This README contains no results of any model run: no win-probability numbers, no Brier scores, no calibration errors, and no gain figures. No claim is made here about whether the swap policy improves win probability. Outcomes and numbers appear only in the gate run report produced by the pipeline.

## Method

**Outcome model.** A ball-by-ball outcome model is fitted out of season, using leave-one-season-out fitting (the model used for a season never saw that season's matches). Features include balls-faced groups (0, 5, 10, 20, 30), required run rate entered both linearly and squared (the rate is capped at 36), and shrunk batter and match effects. The model is fitted with an L2 penalty, `C=1`.

**Swap policy.** The swap policy is dynamic: at every decision point it re-evaluates the current match state and acts only where all conditions below hold.

**Decision points.** The start of each over from the 11th to the 19th inclusive, and only when:

- the chasing side has at most 8 wickets down;
- a replacement is available;
- a batter at the crease has faced 10 or more balls with a strike rate below 120.

**Replacement choice.** The incoming batter is the unused squad or sub-in player with the highest shrunk run-scoring effect, excluding players who have already been substituted out.

**Simulation.** Paired Monte Carlo simulations compare the swap policy against keeping the set batter on the same simulated match states: 20,000+ paired simulations for the main estimates, and 4,000 paired simulations per bootstrap refit across 100 match-level bootstraps.

**IPL Impact Player era (2023 onwards).** From 2023, the IPL Impact Player rule changes which substitutions are possible. 2023+ is reported with its own noise level, and an audit rule frozen on data up to and including 2022 is scored once on 2023+.

## Validation

The gate run reports pass/fail per gate; the outcomes are not stated in this README.

- **Gate A (outcome model).** The model's Brier score must be within 0.005 of an unpenalised logistic baseline using runs needed, balls left, and wickets lost, and its calibration error must be at most 4 percentage points over 5 equal-weight bins.
- **Gate B (policy).** An innings shows a gain if at least one decision point has a gain of 2+ points with a bootstrap 5th percentile above 0. At least 5% of eligible innings must show a gain, and that rate must be at least twice the null rate. The full definitions are in `PREREGISTRATION.md`.
- **Null check.** 10 simulated copies with no retirements are run, to measure how often apparent gains arise when no swaps are made.
- **Sensitivity analyses** are planned, never change a verdict, and have not been run.

## Limits

- The evidence is observational. No causal claims are made, and nothing here says what any team would have done or would have won.
- The scope is the IPL only; nothing extends to other competitions or formats.
- The policy is not validated by real-world retirements; all evidence comes from simulation.
- Ball-by-ball bowler, matchup, and fielding specifics are not modelled beyond the fitted effects included in the outcome model.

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

## Run the Phase 3 gate & null pipeline

Quick smoke run (2 seasons, 500 sims, 3 boots; outputs under `data/out/quick`, stamped `NOT A GATE RESULT`):

```bash
python -m swappoint.run --stage gate --quick
python -m swappoint.run --stage null --quick
```

Full stages (outputs under `data/out/gate_run`; the gate report is written to `GATE.md`):

```bash
python -m swappoint.run --stage gate
python -m swappoint.run --stage null
python -m swappoint.report_gate
```

Parallel workers are selected with `--jobs` (default `1`, max `3`). `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` are set automatically, and runs are resumable per season/rep, so an interrupted run can be resumed by re-running the same command.

## How to reproduce

After completing Setup and downloading the data, run the full gate pipeline from the repository root with:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_gate.ps1
```

The run is resumable per season and per replication: if it is interrupted for any reason, re-run the same command to continue from where it stopped.

## Prior work

- Prior work on slow starts: Misra, [set-batter-2026.pdf](https://www.cs.columbia.edu/~misra/set-batter-2026.pdf). This project cites that work on slow starts only; slow starts are treated as known, not as a discovery of this project.
- Ball-by-ball cricket simulators already exist; this project does not claim novelty for match simulation. Its scope is limited to the retirement decision described above, evaluated on IPL data.

## AI tools used

- Code was written by ASI:One and Nebius-hosted models.
- Google Antigravity was used to apply the code.
- An AI assistant planned the study and reviewed the write-up.

## Data source and license

Data source: [Cricsheet](https://cricsheet.org/), licensed under the
[ODC Attribution License](https://opendatacommons.org/licenses/by/1-0/).

> Contains information from Cricsheet which is made available under the ODC Attribution License.
