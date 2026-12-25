"""EXPLORATORY, chosen after the main result was seen. Splits the frozen comparison by over group.

Fixed before running: overs 11-14, 15-17, 18-19; same price models, match resamples and seed as the
study. "Price falls late" only if the 18-19 price range lies wholly below the 11-14 range.
It never changes the headline or verdict. Writes study2/exploratory_overs.json.
"""
import json
from pathlib import Path

import pandas as pd

import study2_run as s
from swappoint import gap

GROUPS = [("11-14", 11, 14), ("15-17", 15, 17), ("18-19", 18, 19)]


def split(df, point_fn, fns):
    stuck, new = gap.stuck_states(df), gap.arrivals(df)
    matches = sorted(df["match_id"].unique())
    point = s.prices_for(point_fn, stuck)
    sets = [s.prices_for(f, stuck) for f in fns]
    out = []
    for name, lo, hi in GROUPS:
        a, b = stuck["over"].between(lo, hi).to_numpy(), new["over"].between(lo, hi)
        g, _, c = s.compare(stuck[a], new[b], point[a], [p[a] for p in sets], matches)
        out.append({"overs": name, "price": c["price"], "gap": c["gap"], "D": c["D"],
                    "stuck_cases": int(g["total"]), "matched": int(g["matched"])})
    return out


def main():
    ipl = json.loads(Path("study2/ipl.json").read_text(encoding="utf-8"))
    fns = [s.predictor(m) for m in ipl["bootstrap_models"]]
    fn = s.predictor(ipl["model"])
    frames = {"ipl": s.ipl_table()[0], "bbl": s.bbl_table("data/bbl/raw")[0]}
    out = {"exploratory": True, "leagues": {k: split(v, fn, fns) for k, v in frames.items()}}
    Path("study2/exploratory_overs.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
