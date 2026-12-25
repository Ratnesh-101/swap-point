# Swap Point

**In similar situations, new batters did not usually make back the price of the wicket.** New batters scored fewer runs than the stuck batters they were compared with.

In T20 cricket a team may "retire out" a slow batter mid-innings and send in a new one. He cannot return, and it costs one of the team's 10 outs, called wickets. We asked how many extra runs the new batter must score to repay that out, and whether new batters usually manage it.

Live site: https://ratnesh-101.github.io/swap-point/

![The finding, shown on a cricket pitch](docs/screenshot.png)

## Result

Runs, with 90% ranges.

| | IPL, India | Big Bash, Australia (fresh test) |
|---|---|---|
| Price of the out | 8.5 (6.9 to 10.3) | 8.7 (7.1 to 10.8) |
| Stuck batters scored, next 12 balls | 11.7 | 11.7 |
| New batters scored, next 12 balls | 9.8 | 8.9 |
| Gap, new minus stuck, next 12 balls | −1.9 (−2.3 to −1.5) | −2.7 (−3.3 to −2.1) |

A new batter's lead over a stuck one covered the price in 22 of 100 IPL pairs and 18 of 100 Big Bash pairs.

We already knew which way the IPL result pointed. Big Bash was the fresh test: the code was committed before its data was downloaded, and it was run once.

## Method

- **Stuck batter:** 10 or more balls faced, scoring below 120 runs per 100 balls, at the start of an over from 11 to 19.
- **New batter:** first ball faced in overs 11 to 19.
- **Matching:** same over, similar required run rate, and one more wicket down for the new batter, which is what a replacement would face.
- **Price:** the fewest extra runs that restore the win chance lost by one more wicket, from a small model in which win chance always falls with more runs needed, fewer balls left or more wickets lost. Predicted one season at a time, its calibration error was 0.3 points on IPL and, applied unchanged, 3.2 on Big Bash (pass mark: 4 or less). Its Brier score was slightly worse than the simple linear model's in both leagues (IPL 0.1298 v 0.1289, Big Bash 0.1168 v 0.1122), within the limit set in advance.
- **Checks:** ranges come from resampling whole matches. Shuffling the stuck and new labels removes the gap. Refitting the price on Big Bash lowers it from 8.7 to 5.8, with the same verdict.

The definitions, pass marks and headline wording were fixed in [STUDY2.md](STUDY2.md) before this modelling.

**Exploratory, chosen after seeing the main result:** split into overs 11–14, 15–17 and 18–19, the price falls late in both leagues, and new batters still fall short of it in every period.

## Limits

- This is a comparison, not proof of cause. Wickets lost also reflects team strength.
- Batters still in are not a random group, and matched batters may still differ in skill.
- Most new batters came in after an out, not a swap.
- We counted 12 balls. A new batter may score more later, and the price covers the rest of the innings.
- Since 2023 the IPL gap is smaller, and its range includes zero. It still falls short of the price.
- Prices are shown only for 1 to 5 outs used and 12 to 60 balls left. The fit is unreliable beyond that. A price needs 50 IPL matches behind it, on the coach card and in the calculator.
- Nothing here extends beyond these two leagues.

## What we got wrong

Our first model tried to say when to swap. It failed both tests we set in advance ([GATE.md](GATE.md)), so we do not use its advice. That work is described in [docs/method.md](docs/method.md).

**Bugs fixed before the second study was frozen.** (1) The share of pairs covering the price looked up new batters' runs through the wrong index. (2) The "retired out" list read a file layout Cricsheet does not use. (3) Matching ran the wrong way, pairing stuck batters with new batters on one fewer wicket instead of one more. A crash in the same code was also fixed. Before the fixes, the only IPL output seen from this code was a check on one match in seven that printed group sizes, match counts (344 against 503) and pass or fail flags: no gap, price or verdict.

**Retired-out cases.** STUDY2.md mentions 3 retired-out deliveries because it counted chases only. There are 6 in total, 3 in chases and 3 in first innings. These are examples, not evidence.

| Date | Batter | Innings | Runs (balls) |
|---|---|---|---|
| 2022-04-10 | R Ashwin | 1st | 28 (23) |
| 2023-05-17 | Atharva Taide | 2nd | 55 (42) |
| 2023-05-26 | B Sai Sudharsan | 1st | 43 (31) |
| 2025-04-04 | Tilak Varma | 2nd | 25 (23) |
| 2025-04-08 | DP Conway | 2nd | 69 (49) |
| 2026-04-11 | A Mhatre | 1st | 59 (36) |

## Reproduce

Python 3.13. Unzip https://cricsheet.org/downloads/ipl_json.zip into `data/raw` and https://cricsheet.org/downloads/bbl_json.zip into `data/bbl/raw`.

```bash
python -m pip install -r requirements.txt
python -m swappoint.build
python study2_run.py ipl
python study2_run.py bbl
python study2_exploratory.py
python study2_site_data.py
python -m pytest -q
python -m http.server -d docs
```

Cricsheet updates its files, so later downloads can change the numbers.

## Credits

Contains information from [Cricsheet](https://cricsheet.org/) which is made available under the [ODC Attribution License](https://opendatacommons.org/licenses/by/1-0/). Slow starts are established in [earlier research](https://www.cs.columbia.edu/~misra/set-batter-2026.pdf), not our discovery.

**AI tools used:** ASI:One and Nebius-hosted models wrote much of the code and Google Antigravity applied it. An AI assistant planned the studies, reviewed the work and wrote parts of the code, including the run scripts and page wiring.
