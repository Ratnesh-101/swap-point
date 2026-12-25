"""Build docs/data/study2.json from the saved study outputs.

Display limits, fixed before the match counts were looked at (the fit is unreliable at the edges):
prices are shown only for 1-5 outs used and 12-60 balls left, and only if at least 50 IPL matches reached
that state (balls left, outs used) at the start of an over. Balls left between over starts use the count at
the start of that over. The calculator and the coach card share this rule.
"""
import json
from pathlib import Path

import pandas as pd

from swappoint import price

CARD_BALLS, CARD_OUTS, MIN_MATCHES = [60, 48, 36, 24, 12], [1, 2, 3, 4, 5], 50
CALC_BALLS, CALC_OUTS = range(12, 61), range(1, 6)
NAMES = {"ipl": "IPL, India", "bbl": "Big Bash, Australia"}
KEYS = ("price", "gap", "D", "stuck", "made", "breakEven")


def outcome_for(d):
    return "A" if d["hi"] < 0 else "B" if d["lo"] > 0 else "C"


def cell_counts(df):
    rows = price.training_rows(df)
    return {f"{b}-{o}": int(rows.loc[(rows["legal_balls_left"] == b) & (rows["wickets_lost"] == o),
                                     "match_id"].nunique()) for b in range(12, 61, 6) for o in CALC_OUTS}


def build(ipl, bbl, exploratory, counts):
    if ipl["outcome"] != outcome_for(ipl["D"]) or not ipl["placebo"]["pass"]:
        raise ValueError("IPL outcome does not follow the preregistered rule")
    if ipl["fallback_linear"]:
        raise ValueError("fallback model: the page needs the single-price layout")
    late = ipl["since2023"]
    ipl_rows = exploratory["leagues"]["ipl"]
    grid = {f"{b}-{o}": ipl["grid"][f"{b}-{o}"] if counts[f"{(b + 5) // 6 * 6}-{o}"] >= MIN_MATCHES else None
            for b in CALC_BALLS for o in CALC_OUTS}
    cells = {f"{b}-{o}": grid[f"{b}-{o}"] for b in CARD_BALLS for o in CARD_OUTS}
    width = lambda c: c["hi"] - c["lo"]
    rows = [[cells[f"{b}-{o}"] for o in CARD_OUTS] for b in CARD_BALLS]
    jump = all(r[-1] and r[-2] and r[-1]["v"] > 1.5 * r[-2]["v"] for r in rows)
    widest = all(r[-1] and all(width(r[-1]) >= width(c) for c in r[:-1] if c) for r in rows)
    bbl_rows = exploratory["leagues"]["bbl"]
    late_in = lambda r: bool(r[2]["price"]["hi"] < r[0]["price"]["lo"])
    return {
        "outcome": ipl["outcome"],
        "leagues": [{"key": k, "name": NAMES[k], **{x: d[x] for x in KEYS}} for k, d in (("ipl", ipl), ("bbl", bbl))],
        "coveredPer100": ipl["share_repaid"] * 100,
        "fewer_runs": bool(ipl["gap"]["hi"] < 0 and bbl["gap"]["hi"] < 0),
        "since2023_smaller": bool(late["gap"]["v"] > ipl["gap"]["v"] and late["gap"]["lo"] <= 0 <= late["gap"]["hi"]
                                  and late["D"]["hi"] < 0),
        "limits_outs": [min(CALC_OUTS), max(CALC_OUTS)], "limits_balls": [min(CALC_BALLS), max(CALC_BALLS)],
        "grid": grid,
        "card": {"balls": CARD_BALLS, "outs": CARD_OUTS, "min_matches": MIN_MATCHES,
                 "cells": cells, "jumps_at_five": bool(jump), "five_widest": bool(widest)},
        "exploratory": {
            "leagues": [{"name": NAMES[k], "groups": v} for k, v in exploratory["leagues"].items()],
            "price_falls_late": {"ipl": late_in(ipl_rows), "bbl": late_in(bbl_rows)},
            "all_short": all(g["D"]["hi"] < 0 for v in exploratory["leagues"].values() for g in v),
            "covered": [f"{NAMES[k]}, overs {g['overs']}" for k, v in exploratory["leagues"].items()
                        for g in v if g["D"]["lo"] > 0],
        },
    }


def main():
    read = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    df = pd.read_csv("data/processed/deliveries.csv.gz", dtype={"match_id": str}, keep_default_na=False)
    counts = cell_counts(df)
    out = build(read("study2/ipl.json"), read("study2/bbl.json"), read("study2/exploratory_overs.json"), counts)
    Path("docs/data/study2.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print("IPL matches behind each card cell:")
    for b in range(60, 11, -6):
        print(f"  {b} balls:", [counts[f"{b}-{o}"] for o in CALC_OUTS])


if __name__ == "__main__":
    main()
