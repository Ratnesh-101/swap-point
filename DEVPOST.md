# Swap Point

When a captain sends in a pinch-hitter mid-chase, does it help? Swap Point doesn't guess: we fit a ball-by-ball model and simulator, then audit them honestly against pre-registered gates.

## Features

- **Captain's call** — Keep vs Pinch-Hit swap replayed across 5 real IPL chases: what happened, plus historical slow-vs-new batter rates with selection-bias warnings.
- **Chase calculator** — win-probability estimates with and without the swap cost. No verdict; you decide.
- **Honest model audit** — calibration chart and Gate A/B table over 1,185 IPL matches, 945 chases, 4,121 decision moments.
- **Printable Coach Card** — separates known, suggestive, and unknown.

## Audit results

- **Gate A: FAIL** — 5-bin calibration error 4.6 pts (limit 4.0); logistic baseline 0.9 pts; Brier 0.1244 vs 0.1266.
- **Gate B: FAIL** — 0 of 945 chases (0.0%; needs 5%); max +0.46 pts, median -6.0 pts. No swap/keep/too-close verdict.
- Slow batters (10+ balls, SR <120) score 1.47 runs/ball over their next 12 (n=4,801) vs 1.23 for new batters' first 10 (n=3,337). Prior work: https://www.cs.columbia.edu/~misra/set-batter-2026.pdf

## Impact

Shows analysts how a plausible simulator can fail a calibration check. Analysts get a calibrated logistic baseline (0.9-pt error) and a pre-registered validation template.

Built on Cricsheet data (ODC Attribution License).
