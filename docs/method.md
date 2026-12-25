# Method and first study

This is the earlier project README, kept in full: the data pipeline, the first study (both gates failed) and its limits. The current study is defined in [STUDY2.md](../STUDY2.md). The descriptive file `data/slow.json` mentioned below is no longer shown on the site.


Builds a cleaned, ball-by-ball IPL deliveries dataset from Cricsheet JSON data, and uses it to study one in-match decision in IPL T20 chases: retiring a slow, set batter at the cost of a wicket. Written for readers who do not follow cricket; the decision is explained in plain English in the Problem section below. In the full run, both preregistered gates failed (see Finding); the thresholds were never changed, and no recommendation for or against the swap is made anywhere in this README.

## Problem

In an IPL Twenty20 match, each side bats once and faces at most 120 balls (20 overs of 6 balls each); an innings also ends early if the batting side loses all 10 wickets — cricket's word for outs. When a side bats second — the chasing side — it is trying to overtake the other side's total before it runs out of balls or wickets.

A batter who has been at the crease (batting) for a while is called set: adjusted to the pitch and the bowling. A set batter can still be scoring slowly. This project draws the slow line at a strike rate below 120 — strike rate is runs per 100 balls, so below 1.2 runs per ball.

Cricket also allows a batter to be retired mid-innings; here that retirement costs the batting side a wicket — an out. The decision studied is: at the start of an over between the 11th and the 19th, should the chasing side retire a slow, set batter — accepting the loss of a wicket — and send in a fresh batter?

For readers used to US sports: this is pinch-hitting for a struggling batter, except the swap also costs the team an out. The fresh batter arrives with the side one out closer to the end of the innings. The question is whether the trade raises the chasing team's probability of winning. This is an evaluation of a policy on observational data; it is not a claim that any team should have made, or did make, this decision.

## Finding

**Both preregistered gates failed.** The full pipeline was run and its report written to `GATE.md`. Both gates failed on their original thresholds, and the thresholds were never changed. This README therefore gives no verdict on the swap: not that it helps, not that it hurts, and not that it is too close to call.

### Gate A: outcome model — fail

The outcome model's Brier score was 0.1244 against a baseline of 0.1266. The model was allowed to be at most 0.005 worse than the baseline, so the Brier condition was met. The calibration condition was not:

- 5 equal-weight bins: model calibration error 4.6 points (0.0457), against a limit of 4 points. The baseline scored 0.9 points (0.0090).
- 10 bins: model calibration error 4.7 points.
- 2023-onwards matches: 2.4 points (standard error 1.6).

Model calibration by bin, predicted versus actual:

| Bin | Predicted | Actual |
| --- | --- | --- |
| 1 | 1.4% | 3.8% |
| 2 | 18.5% | 28.1% |
| 3 | 54.1% | 60.8% |
| 4 | 85.8% | 81.9% |
| 5 | 99.3% | 99.5% |

The diagnostic that accompanies this table: the model is too confident. It underpredicts when the chasing side is behind or level and overpredicts when the side is ahead, and it has no current-innings strike-rate feature.

### Gate B: swap policy — fail

An innings was defined as showing a gain if at least one of its decision points had an estimated gain of 2+ points with a bootstrap 5th percentile above 0. The gate required at least 5% of eligible innings to show a gain.

- Innings showing a gain: 0 of 945 (0.0%).
- Largest estimated gain at any single decision point: 0.46 points.
- Median estimated effect across decision points: -6.0 points (-5.98).

The null check (10 simulated copies with no retirements, to measure how often apparent gains arise when no swaps are made) was not run: with a real gain rate of 0.0%, no null rate could change either verdict.

All Gate B numbers are simulation outputs from the model that failed Gate A. The project draws no recommendation from them.

### What is still useful

The run also produced descriptive artifacts in `docs/data/`. They describe what happened in the data; they are not causal estimates and do not evaluate the swap.

- **`docs/data/grid.json` — win-probability lookup grid.** An unpenalised logistic baseline fitted on all seasons, covering runs needed 1-150, balls left 1-60, and wickets lost 0-9.
- **`docs/data/slow.json` — slow-start comparison, descriptive only.** In IPL chases, overs 11-19, among batters who had faced 10 or more balls: batters below a strike rate of 120 averaged 1.47 runs per ball over their next 12 balls (out share 44.4%, n=4,801); batters at or above 120 averaged 1.64 (out share 47.1%, n=7,068); newly arrived batters averaged 1.23 over their first 10 balls (out share 42.2%, n=3,337). Over the next 10 balls, the averages were 1.46 for slow batters (out share 39.9%) and 1.63 for fast batters (out share 42.3%). These are averages with survivorship and selection bias: batters who end up slow are not a random group. Slow starts are a known phenomenon (see Prior work), not a discovery of this project, and nothing here says that swapping would change any of it.
- **`docs/data/captain.json` — five real captain decision points.** Historical IPL moments that illustrate the dilemma. They illustrate the decision; they do not validate the policy.
- **The calibration diagnostic** described under Gate A, showing where the outcome model breaks.

## Method

**Dataset.** The cleaned dataset covers 1,185 included matches (58 excluded) and 137,887 deliveries. The gate run covered 945 eligible innings and 4,121 decision points.

**Outcome model.** A ball-by-ball outcome model is fitted out of season, using leave-one-season-out fitting (the model used for a season never saw that season's matches). Features include how long each batter has been in (balls-faced groups), the required run rate entered both linearly and squared, and shrunk batter and match effects. The model is fitted with an L2 penalty.

**Swap policy.** The swap policy is dynamic: at every decision point it re-evaluates the current match state and acts only where all conditions below hold.

**Decision points.** The start of each over from the 11th to the 19th inclusive, and only when:

- the chasing side has wickets in hand;
- a replacement is available;
- a batter at the crease has faced 10 or more balls with a strike rate below 120.

**Replacement choice.** The incoming batter is the unused squad or sub-in player with the highest shrunk run-scoring effect, excluding players who have already been substituted out.

**Simulation.** Paired Monte Carlo simulations compare the swap policy against keeping the set batter on the same simulated match states, and match-level bootstrap resampling supplies the uncertainty used in Gate B. Simulation counts and the full configuration are recorded in `GATE.md` and `PREREGISTRATION.md`.

**IPL Impact Player era (2023 onwards).** From 2023, the IPL Impact Player rule changes which substitutions are possible. 2023+ is reported with its own noise level. The planned audit (one rule frozen on data up to 2022, scored once on 2023+) was not run, because the gates failed.

## Validation

- **Gate A (outcome model).** The model's Brier score had to be within 0.005 of an unpenalised logistic baseline using runs needed, balls left, and wickets lost, and its calibration error had to be at most 4 percentage points over 5 equal-weight bins. **Result: fail.** The Brier condition was met (0.1244 against 0.1266), but the 5-bin calibration error was 4.6 points against the 4-point limit. The thresholds were never changed.
- **Gate B (policy).** An innings shows a gain if at least one decision point has a gain of 2+ points with a bootstrap 5th percentile above 0, and at least 5% of eligible innings must show a gain. **Result: fail** — 0 of 945 innings (0.0%). The full definitions are in `PREREGISTRATION.md`.
- **Null check.** 10 simulated copies with no retirements were defined, to measure how often apparent gains arise when no swaps are made. They were not run: with a real gain rate of 0.0%, no null rate could change either verdict.
- **Sensitivity analyses** are planned, never change a verdict, and have not been run.

## Limits

- The evidence is observational. No causal claims are made, and nothing here says what any team would have done or would have won.
- The scope is the IPL only; nothing extends to other competitions or formats.
- The policy is not validated by real-world retirements; all evidence comes from simulation.
- Ball-by-ball bowler, matchup, and fielding specifics are not modelled beyond the fitted effects included in the outcome model.
- The outcome model failed Gate A, so the Gate B simulation numbers rest on a miscalibrated model; the descriptive files under `docs/data/` do not depend on the swap simulation.
- The slow-start comparison in `docs/data/slow.json` is descriptive only and carries survivorship and selection bias.
- Both gates failed on their original thresholds, which were never changed; no verdict for or against the swap is drawn.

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
python -m swappoint.report_gate   # needs the null runs
python make_gate_md.py             # real-data results only; produced the committed GATE.md
```

Parallel workers are selected with `--jobs` (default `1`, max `2`). `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` are set automatically, and runs are resumable per season/rep, so an interrupted run can be resumed by re-running the same command.

## How to reproduce

After completing Setup and downloading the data, run the full gate pipeline from the repository root with (the null stage takes days; the committed `GATE.md` comes from the gate stage plus `make_gate_md.py`):

```powershell
powershell -ExecutionPolicy Bypass -File .\run_gate.ps1
```

The run is resumable per season and per replication: if it is interrupted for any reason, re-run the same command to continue from where it stopped.

Then regenerate the descriptive JSON files referenced in the Finding section:

```bash
python site_data.py
```

This writes the files under `docs/data/`, including `grid.json`, `slow.json`, and `captain.json`.

To browse the site data locally, serve the `docs` directory:

```bash
python -m http.server -d docs
```

and open http://localhost:8000.

## Prior work

- Prior work on slow starts: Misra, [set-batter-2026.pdf](https://www.cs.columbia.edu/~misra/set-batter-2026.pdf). This project cites that work on slow starts only; slow starts are treated as known, not as a discovery of this project.
- Ball-by-ball cricket simulators already exist; this project does not claim novelty for match simulation. Its scope is limited to the retirement decision described above, evaluated on IPL data.

## Data credit

Contains information from [Cricsheet](https://cricsheet.org/) which is made available under the [ODC Attribution License](https://opendatacommons.org/licenses/by/1-0/). The cleaned dataset, the gate run inputs, and the files under `docs/data/` are derived from Cricsheet ball-by-ball data.

## AI tools used

- Code was written by ASI:One and Nebius-hosted models.
- Google Antigravity was used to apply the code.
- An AI assistant planned the study and reviewed the write-up.

## Data source and license

Data source: [Cricsheet](https://cricsheet.org/), licensed under the
[ODC Attribution License](https://opendatacommons.org/licenses/by/1-0/).

> Contains information from Cricsheet which is made available under the ODC Attribution License.
