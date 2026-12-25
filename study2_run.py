"""Study 2 (STUDY2.md): python study2_run.py ipl ; python study2_run.py bbl (needs study2/ipl.json)."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from swappoint import baseline, build, gap, gate, load, price

SEED = 20261225
N_PRICE, N_GAP, N_PLACEBO = 200, 2000, 1000
BALLS, OUTS = np.arange(6, 61), np.arange(0, 9)
GRID_RUNS = 150.0


def ipl_table():
    df = pd.read_csv("data/processed/deliveries.csv.gz", dtype={"match_id": str}, keep_default_na=False)
    return df, "data/raw"


def bbl_table(raw):
    """Same exclusions as IPL plus any result method; season = the year the season started."""
    rows, seasons, excluded = [], {}, {}
    for path in sorted(Path(raw).glob("*.json")):
        match = load.load_match(path)
        reason = load.exclusion_reason(match) or ("method" if match["outcome"].get("method") else None)
        if reason:
            excluded[reason] = excluded.get(reason, 0) + 1
            continue
        year, month = int(match["date"][:4]), int(match["date"][5:7])
        seasons[path.stem] = year if month >= 7 else year - 1
        for row in build.chase_rows(match):
            row["match_id"] = path.stem
            rows.append(row)
    df = pd.DataFrame(rows, columns=build.COLUMNS)
    df["season"] = df["match_id"].map(seasons)
    df = df.sort_values(["date", "match_id"], kind="mergesort").reset_index(drop=True)
    print("excluded", excluded)
    return df, raw


def predictor(model):
    return lambda rn, bl, wk: price.predict(model, rn, bl, wk)


def linear_predictor(df):
    model = baseline.fit(df, sorted(df["season"].unique().tolist()))
    return lambda rn, bl, wk: np.where(np.asarray(rn) <= 0, 1.0, baseline.predict(model, rn, bl, wk))


def calibration_of(model, df):
    """An already-fitted model scored on another league, against that league's leave-one-season-out line."""
    rows = price.training_rows(df)
    w = gate.innings_weights(rows["match_id"].to_numpy())
    y = rows["won"].to_numpy(float)
    linear = np.zeros(len(rows))
    for season in rows["season"].unique():
        m = baseline.fit(df, sorted(set(df["season"]) - {season}))
        test = (rows["season"] == season).to_numpy()
        linear[test] = baseline.predict(m, rows["runs_needed"][test], rows["legal_balls_left"][test],
                                        rows["wickets_lost"][test])
    p = price.predict(model, rows["runs_needed"], rows["legal_balls_left"], rows["wickets_lost"])
    out = {"cal5": gate.calibration_error(p, y, w), "brier": gate.brier(p, y, w),
           "brier_linear": gate.brier(linear, y, w)}
    out["pass"] = bool(out["cal5"] <= 0.04 and out["brier"] - out["brier_linear"] <= 0.005)
    return out


def price_models(df, matches):
    """Refit on the first N_PRICE match resamples that gap.bootstrap will draw (same seed)."""
    rows = price.training_rows(df)
    codes = pd.Index(matches).get_indexer(rows["match_id"])
    rng = np.random.default_rng(SEED)
    models = []
    for _ in range(N_PRICE):
        counts = np.bincount(rng.integers(0, len(matches), len(matches)), minlength=len(matches))[codes]
        keep = counts > 0
        sub = rows[keep]
        models.append(price.fit_checked(sub, gate.innings_weights(sub["match_id"].to_numpy()) * counts[keep]))
    return models


def prices_for(fn, states):
    return price.price(fn, states["runs_needed"], states["balls_left"], states["wickets_lost"])


def vl(value, interval):
    return {"v": float(value), "lo": float(interval[0]), "hi": float(interval[1])}


def compare(stuck, new, point, sets, matches):
    g = gap.gap(stuck, new, point)
    ci = gap.bootstrap(stuck, new, sets, n=N_GAP, seed=SEED, matches=matches)
    return g, ci, {"price": vl(g["P"], ci["P"]), "gap": vl(g["G"], ci["G"]), "D": vl(g["D"], ci["D"]),
                   "stuck": vl(g["stuck_mean"], ci["stuck_mean"]), "made": vl(g["new_mean"], ci["new_mean"]),
                   "breakEven": vl(g["breakeven"], ci["breakeven"])}


def grid(point_fn, fns):
    bl, wk = [a.ravel() for a in np.meshgrid(BALLS, OUTS, indexing="ij")]
    point = price.price(point_fn, np.full(bl.size, GRID_RUNS), bl, wk)
    boot = np.array([price.price(f, np.full(bl.size, GRID_RUNS), bl, wk) for f in fns])
    lo, hi = np.percentile(boot, [5, 95], axis=0)
    return {f"{b}-{o}": vl(point[i], (lo[i], hi[i])) for i, (b, o) in enumerate(zip(bl, wk))}


def study(df, raw, fn, fns, matches, extra):
    stuck, new = gap.stuck_states(df), gap.arrivals(df)
    point = prices_for(fn, stuck)
    sets = [prices_for(f, stuck) for f in fns]
    g, ci, out = compare(stuck, new, point, sets, matches)
    out.update(extra)
    placebo = gap.placebo(stuck, new, n=N_PLACEBO, seed=SEED)
    out.update(outcome=gap.verdict(*ci["D"]) if placebo["pass"] else None, placebo=placebo,
               share_repaid=g["share_repaid"], matched=g["matched"], total=g["total"],
               matched_share=g["matched_share"], n_new=g["n_new"], out_stuck=g["out_stuck"], out_new=g["out_new"],
               matches=len(matches))
    same = gap.gap(stuck, new, point, same_wickets=True)
    out["same_wickets"] = {k: same[k] for k in ("G", "P", "D", "matched_share")}
    s23, n23 = (stuck["season"] >= 2023).to_numpy(), new["season"] >= 2023
    if s23.any() and n23.any():
        late = sorted(df.loc[df["season"] >= 2023, "match_id"].unique())
        out["since2023"] = compare(stuck[s23], new[n23], point[s23], [p[s23] for p in sets], late)[2]
    return out


def run(league, raw):
    df, raw = ipl_table() if league == "ipl" else bbl_table(raw)
    matches = sorted(df["match_id"].unique())
    rows = price.training_rows(df)
    fitted = price.fit_checked(rows, gate.innings_weights(rows["match_id"].to_numpy()))
    if league == "ipl":
        cal = price.evaluate(df)
        models = price_models(df, matches)
        fallback = not cal["pass"]
        fn = linear_predictor(df) if fallback else predictor(fitted)
        rng = np.random.default_rng(SEED)
        fns = [predictor(m) for m in models]
        if fallback:
            fns = []
            for _ in range(N_PRICE):
                take = rng.choice(matches, len(matches))
                fns.append(linear_predictor(pd.concat([df[df["match_id"] == m] for m in take])))
        extra = {"league": "IPL, India", "fallback_linear": fallback, "calibration": cal, "model": fitted,
                 "bootstrap_models": models, "retired_out": gap.retired_out(raw)}
        out = study(df, raw, fn, fns, matches, extra)
        out["grid"] = grid(fn, fns)
    else:
        ipl = json.loads(Path("study2/ipl.json").read_text(encoding="utf-8"))
        fns = [predictor(m) for m in ipl["bootstrap_models"]]
        extra = {"league": "Big Bash, Australia", "fallback_linear": ipl["fallback_linear"],
                 "calibration": calibration_of(ipl["model"], df)}
        out = study(df, raw, predictor(ipl["model"]), fns, matches, extra)
        secondary = price_models(df, matches)
        second = study(df, raw, predictor(fitted), [predictor(m) for m in secondary], matches,
                       {"calibration": price.evaluate(df), "model": fitted})
        out["secondary"] = second
        out["replicates"] = out["outcome"] == ipl["outcome"]
    Path("study2").mkdir(exist_ok=True)
    Path(f"study2/{league}.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"wrote study2/{league}.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("league", choices=["ipl", "bbl"])
    parser.add_argument("--raw", default="data/bbl/raw")
    args = parser.parse_args()
    run(args.league, args.raw)
