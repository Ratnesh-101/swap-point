# STUDY2.md (preregistration)

## 1 Question

Plain English: "How many extra runs must a new batter score to repay the wicket, and do new batters usually manage it?"

For readers new to cricket: the batting team scores runs; each dismissal costs one of its 10 outs, and the innings ends when the outs or balls run out. Retiring a batter mid-innings uses up one of the team's 10 outs, so a replacement must score extra runs to repay it.

This is a second, separate study. The first study's two preregistered gates FAILED (GATE.md); that stands and its files are not edited.

## 2 Already seen before writing this

IPL results here are exploratory; BBL is the fresh test.

- Gates (failed model): calibration error 4.6 points vs limit 4; 0 of 945 innings showed a 2-point gain; largest gain 0.46 points; median -6.0 points.
- docs/data/slow.json (IPL, unmatched, unequal windows): stuck batters 1.47 runs/ball over next 12 balls; other set 1.64; new batters 1.23 over first 10 balls.
- Unpublished matched IPL look during diagnosis: over 10 balls, one extra wicket down, stuck batters 10.35 runs, new batters 8.57. So the likely IPL direction is known: new batters scored less.
- Model check: in over 15 the failed model gave a new batter 1.08 runs/ball, a batter on 20-29 balls 1.43.
- Current linear baseline: about 8.5 runs per wicket everywhere by construction; not a finding.
- IPL has 3 "retired out" deliveries in the chases table.

## 3 Data

IPL second-innings chases, already processed: 1185 matches, seasons 2008-2026. Fresh test: Big Bash League chases, https://cricsheet.org/downloads/bbl_json.zip, not downloaded until the code is frozen and committed. Exclusions for both: no result, tie, any D/L or other method, second-innings target not from 20 overs, super overs.

## 4 Price of a wicket (model)

Model: P(win)=logistic((Z(u,w)-runs_needed)/(s0+s1*sqrt(u))); u = legal balls left; w = wickets in hand (10 - wickets lost); Z(u,w)=Z0(w)*(1-exp(-r0*u/Z0(w))); Z0(w) non-decreasing in w. Fitted by maximum likelihood with scipy; no new libraries.

Required: win chance falls with more runs needed, fewer balls left, more wickets lost, checked on the whole grid runs 1-200, balls 1-120, wickets lost 0-9. If the balls direction fails, set s1=0 and refit.

Evaluation: leave-one-season-out; rows = start of every over 6-20; each innings weighted equally. PASS: 5-equal-weight-bin calibration error <=4 points AND Brier no more than 0.005 worse than the current linear baseline. If it fails, use the linear baseline and call the price an average.

Price(state)=smallest whole number x>=0 with P(runs_needed-x, balls, wickets lost+1) >= P(runs_needed, balls, wickets lost). Not defined when the extra wicket would end the innings. 90% intervals: 200 resamples of whole matches.

State everywhere: wickets lost also reflects team strength, so this is an estimated price, not a causal cost.

## 5 Can a new batter repay it

Stuck state: start of an over 11-19, a batter at either end with 10+ balls faced, strike rate strictly below 120. New arrival: a batter's first ball faced in overs 11-19, state taken at that ball.

Window for BOTH: next 12 balls faced (wides not counted), runs off the bat, ending early at an out or innings end. Out rate reported separately.

Matching cells: over; required run rate band (<6, 6-8, 8-10, 10-12, 12-15, 15+); wickets lost, the new batter's wickets lost = stuck state's +1 (the state a replacement would face). Sensitivity: same wickets lost.

G = new minus stuck mean runs per cell, weighted by stuck states; report share of stuck states matched (below 80% is reported as limited coverage). P = mean price over the same matched stuck states. PRIMARY: D=G-P, 90% interval from 2000 resamples of whole matches (price model refit inside the first 200; rest reuse those prices).

Also: share of new-versus-stuck pairs in a cell where the new batter's runs minus the stuck batter's runs >= the price.

Placebo: shuffle stuck/new labels within cells 1000 times. PASS if the mean shuffled gap is within 0.25 runs of 0. If it fails, no comparison headline is published.

2023 onwards reported separately, with no separate verdict.

## 6 Wording fixed for each outcome

A (interval of D wholly below 0): "In similar situations, new batters did not usually make back the price of the wicket."

B (wholly above 0): "In similar situations, new batters outscored stuck batters by more than the estimated price of the wicket."

C (includes 0): "Too close to call: the gap and the price cannot be told apart."

Never "should swap" or "would have won". Every headline carries G and P with their ranges.

## 7 Replication on BBL (run once)

Primary: the IPL-fitted price model applied unchanged to BBL states, calibration checked against the same pass mark; gap G computed with identical definitions. Secondary: same model form fitted within BBL. Replicates=same letter A/B/C as IPL. Whatever it shows is reported; no refitting or redefinition afterwards. BBL rule differences (e.g. its own substitution and powerplay rules) are disclosed.

## 8 Limits

Batters still in are not a random group; new arrivals usually follow a real wicket, not a choice; 12 balls is only part of what remains of an innings, so later extra scoring is not counted; batter quality, bowlers and pitch are not matched. No causal claim. "Retired out" cases: listed as case studies with their count; they validate nothing.
