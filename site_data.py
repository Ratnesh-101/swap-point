"""Generate the JSON data files consumed by the swap-point site.

Running ``python site_data.py`` writes:

    docs/data/summary.json
    docs/data/calibration.json
    docs/data/grid.json
    docs/data/slow.json
    docs/data/captain.json

Every published number is derived here from the project's own data
(``data/processed/deliveries.csv.gz`` and ``data/out/gate_run/real/*/``)
through the ``swappoint`` package.  Gate results are reported at the
unchanged thresholds, and no file makes causal or counterfactual claims.

slow.json / captain.json semantics (documented per SITE-CANON.md):

* Only chasing innings (``target > 0``) are used.  All state columns in
  the file are pre-delivery, and ``batter_runs``/``batter_balls`` exist
  for the striker only, so each batter's cumulative runs and balls faced
  (``wides == 0``) are tracked through the innings; tracked values for
  the striker are re-seeded from the file on every strike.
* Set-batter observations are recorded at the first delivery of each
  over 11..19 for every batter then at the crease (striker or
  non-striker) with at least 10 balls faced.  The batter is "slow" when
  ``100 * runs < 120 * balls`` (strike rate under 120), otherwise
  "fast".  The follow-up window is that batter's next K balls faced
  (``wides == 0``, K = 12 or 10) within the same innings, starting at
  the over-start delivery (counted when the batter faces it); window
  outs are dismissals of that batter on those K deliveries.
* ``n`` counts every qualifying batter-over observation, including
  observations whose window contains no balls faced (such observations
  contribute no runs and no outs).  ``runs_per_ball`` divides total
  window runs by total window balls faced; ``out_share`` divides total
  window outs of the batter by ``n``.
* ``new_first10`` covers batters whose first ball faced in the innings
  (``wides == 0`` with ``batter_balls == 0``) falls in overs 11..19;
  their first 10 balls faced form the window.
* captain.json snapshots the first over start in overs 12..17 of a
  chase where the striker is a slow set batter (one snapshot per
  match).  The five published examples are chosen deterministically to
  span outcomes (chase won/lost, batter dismissed or not) and seasons.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swappoint import baseline, gate  # noqa: E402  (project root added above)

DELIVERIES_CSV = ROOT / "data" / "processed" / "deliveries.csv.gz"
GATE_RUN_DIR = ROOT / "data" / "out" / "gate_run" / "real"
OUTPUT_DIR = ROOT / "docs" / "data"

# Gate thresholds, exactly as fixed in SITE-CANON.md (never changed).
GATE_A_LIMIT = 0.04
GATE_A_BRIER_MARGIN = 0.005
GATE_B_NEEDED = 0.05

NUMERIC_COLUMNS = (
    "over", "ball_seq", "runs_batter", "runs_extras", "runs_total",
    "wides", "noballs", "byes", "legbyes", "penalty", "legal",
    "is_wicket", "target", "runs_needed", "legal_balls_left",
    "wickets_lost", "batter_runs", "batter_balls",
)

INNINGS_COLUMNS = (
    "match_id", "date", "season", "venue", "batting_team", "bowling_team",
    "over", "striker", "non_striker", "runs_batter", "runs_total", "wides",
    "is_wicket", "player_out", "target", "runs_needed", "legal_balls_left",
    "wickets_lost", "batter_runs", "batter_balls",
)

SET_MIN_BALLS = 10        # a batter is "set" from 10 balls faced onwards
SET_OVER_FIRST = 11       # overs 11..19 hold the set-batter checkpoints
SET_OVER_LAST = 19
SLOW_STRIKE_RATE = 120    # slow: 100 * runs < 120 * balls
CAPTAIN_OVER_FIRST = 12   # captain.json snapshots overs 12..17
CAPTAIN_OVER_LAST = 17
CAPTAIN_EXAMPLES = 5

SLOW_GROUP_NAMES = ("slow_next12", "fast_next12", "slow_next10", "fast_next10", "new_first10")
SLOW_WINDOW_BALLS = {
    "slow_next12": 12,
    "fast_next12": 12,
    "slow_next10": 10,
    "fast_next10": 10,
    "new_first10": 10,
}


def _as_int(series: pd.Series) -> pd.Series:
    """Coerce a state/count column to int, tolerating blanks and true/false."""
    s = series
    if s.dtype == object:
        s = s.astype(str).str.strip().str.lower()
        s = s.map(lambda v: {"true": "1", "false": "0"}.get(v, v))
    return pd.to_numeric(s, errors="coerce").fillna(0).astype(int)


def load_deliveries(path: Path = DELIVERIES_CSV) -> pd.DataFrame:
    """Load ``data/processed/deliveries.csv.gz``.

    ``match_id`` stays a string and blank fields stay blank strings
    (``keep_default_na=False``); numeric state/count columns are coerced
    to ints for the arithmetic in this module.
    """
    df = pd.read_csv(path, dtype={"match_id": str}, keep_default_na=False)
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = _as_int(df[col])
    return df


def load_gate_frames(base: Path = GATE_RUN_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Concatenate every ``real/*/gate_a.csv`` and ``real/*/gains.csv``.

    Returns ``(df_a, df_gains)`` in that order.
    """
    a_frames = [pd.read_csv(p, dtype={"match_id": str}) for p in sorted(base.glob("*/gate_a.csv"))]
    g_frames = [pd.read_csv(p, dtype={"match_id": str}) for p in sorted(base.glob("*/gains.csv"))]
    if a_frames:
        df_a = pd.concat(a_frames, ignore_index=True)
    else:
        df_a = pd.DataFrame(columns=["match_id", "season", "p_model", "p_base", "won"])
    if g_frames:
        df_gains = pd.concat(g_frames, ignore_index=True)
    else:
        df_gains = pd.DataFrame(columns=["match_id", "gain"])
    return df_a, df_gains


def build_summary(deliveries: pd.DataFrame, df_a: pd.DataFrame, df_gains: pd.DataFrame) -> dict:
    """Build the payload for ``docs/data/summary.json``."""
    if len(df_gains):
        flags = gate.flags(df_gains)
        innings = int(len(flags))
        shown = int(flags.sum())
        rate = float(flags.mean())
    else:
        innings, shown, rate = 0, 0, 0.0
    ga = gate.gate_a(df_a[["match_id", "season", "p_model", "p_base", "won"]])
    cal5_base = float(
        gate.calibration_error(
            df_a["p_base"],
            df_a["won"],
            gate.innings_weights(df_a["match_id"]),
            bins=5,
        )
    )
    if len(df_gains):
        max_gain_pts = float(df_gains["gain"].max() * 100)
        median_gain_pts = float(df_gains["gain"].median() * 100)
    else:
        max_gain_pts = 0.0
        median_gain_pts = 0.0
    return {
        "matches": int(deliveries["match_id"].nunique()),
        "innings_eligible": int(df_gains["match_id"].nunique()),
        "decision_points": int(len(df_gains)),
        "gate_a": {
            "brier_model": float(ga["brier_model"]),
            "brier_base": float(ga["brier_base"]),
            "cal5_model": float(ga["cal5"]),
            "cal5_base": cal5_base,
            "limit": GATE_A_LIMIT,
            "brier_margin": GATE_A_BRIER_MARGIN,
            "pass": bool(ga["pass"]),
        },
        "gate_b": {
            "shown": shown,
            "innings": innings,
            "rate": rate,
            "needed": GATE_B_NEEDED,
            # pass requires rate >= needed; the null-copy comparison is only
            # run once the real rate clears the bar, so no null frames here.
            "pass": bool(rate >= GATE_B_NEEDED),
        },
        "max_gain_pts": max_gain_pts,
        "median_gain_pts": median_gain_pts,
    }


def _weighted_bins(values: np.ndarray, targets: np.ndarray, w: np.ndarray, nbins: int = 5):
    """Equal-weight-mass bins over ascending-sorted values.

    Bin assignment follows ``np.minimum((nbins * (w.cumsum() - w / 2) /
    w.sum()).astype(int), nbins - 1)``; each bin reports the weight-
    averaged value and target.
    """
    total = float(w.sum())
    if w.size == 0 or total <= 0:
        return [(0.0, 0.0)] * nbins
    idx = np.minimum((nbins * (w.cumsum() - w / 2) / total).astype(int), nbins - 1)
    out = []
    for b in range(nbins):
        mask = idx == b
        w_bin = w[mask]
        w_sum = float(w_bin.sum())
        if w_sum > 0:
            pred = float((values[mask] * w_bin).sum() / w_sum)
            act = float((targets[mask] * w_bin).sum() / w_sum)
        else:
            pred = 0.0
            act = 0.0
        out.append((pred, act))
    return out


def build_calibration(df_a: pd.DataFrame) -> dict:
    """Build the payload for ``docs/data/calibration.json`` (5 bins)."""
    empty = {"predicted": 0.0, "actual": 0.0, "baseline_predicted": 0.0, "baseline_actual": 0.0}
    w = np.asarray(gate.innings_weights(df_a["match_id"]), dtype=float)
    if w.size == 0:
        return {"bins": [dict(empty) for _ in range(5)]}
    p_model = df_a["p_model"].to_numpy(dtype=float)
    p_base = df_a["p_base"].to_numpy(dtype=float)
    won = df_a["won"].to_numpy(dtype=float)
    model_order = np.argsort(p_model, kind="stable")
    base_order = np.argsort(p_base, kind="stable")
    model_bins = _weighted_bins(p_model[model_order], won[model_order], w[model_order])
    base_bins = _weighted_bins(p_base[base_order], won[base_order], w[base_order])
    bins = []
    for (pred, act), (base_pred, base_act) in zip(model_bins, base_bins):
        bins.append({
            "predicted": pred,
            "actual": act,
            "baseline_predicted": base_pred,
            "baseline_actual": base_act,
        })
    return {"bins": bins}


def build_grid(deliveries: pd.DataFrame, model=None) -> dict:
    """Build the payload for ``docs/data/grid.json``.

    Fits ``swappoint.baseline`` on the full deliveries frame (unless a
    fitted ``model`` is passed) and predicts win probability for
    runs 1..150, balls 1..60, wickets 0..9 in ``(runs, balls, wkts)``
    C order, each rounded to 3 decimals.
    """
    if model is None:
        model = baseline.fit(deliveries, sorted(deliveries["season"].unique().tolist()))
    runs = np.arange(1, 151)
    balls = np.arange(1, 61)
    wkts = np.arange(0, 10)
    grid_r, grid_b, grid_w = np.meshgrid(runs, balls, wkts, indexing="ij")
    p = np.asarray(
        baseline.predict(model, grid_r.ravel(), grid_b.ravel(), grid_w.ravel()),
        dtype=float,
    )
    return {
        "runs": runs.tolist(),
        "balls": balls.tolist(),
        "wkts": wkts.tolist(),
        "p": np.round(p, 3).tolist(),
    }


def _chase_innings_rows(deliveries: pd.DataFrame):
    """Yield each chasing innings (``target > 0``) as a list of row dicts."""
    chase = deliveries.loc[deliveries["target"] > 0, list(INNINGS_COLUMNS)]
    for _, rows_df in chase.groupby(["match_id", "batting_team"], sort=False):
        yield rows_df.to_dict("records")


def _innings_observations(rows):
    """Scan one innings in delivery order; return follow-window anchors.

    Each anchor is ``(group, batter, start_row)``.  See the module
    docstring for the observation rules.
    """
    tracked = {}
    seen_overs = set()
    anchors = []
    for i, row in enumerate(rows):
        striker = row["striker"]
        non_striker = row["non_striker"]
        over = row["over"]
        st_runs = row["batter_runs"]
        st_balls = row["batter_balls"]
        ns_runs, ns_balls = tracked.get(non_striker, (0, 0))
        at_over_start = over not in seen_overs
        if at_over_start and SET_OVER_FIRST <= over <= SET_OVER_LAST:
            for batter, b_runs, b_balls in (
                (striker, st_runs, st_balls),
                (non_striker, ns_runs, ns_balls),
            ):
                if b_balls >= SET_MIN_BALLS:
                    kind = "slow" if 100 * b_runs < SLOW_STRIKE_RATE * b_balls else "fast"
                    anchors.append((f"{kind}_next12", batter, i))
                    anchors.append((f"{kind}_next10", batter, i))
        faced = row["wides"] == 0
        if faced and SET_OVER_FIRST <= over <= SET_OVER_LAST and st_balls == 0:
            anchors.append(("new_first10", striker, i))
        tracked[striker] = (st_runs + row["runs_batter"], st_balls + (1 if faced else 0))
        seen_overs.add(over)
    return anchors


def _follow_window(rows, start, batter, k):
    """Aggregate a batter's next ``k`` balls faced (``wides == 0``).

    Returns ``(runs, outs, balls)``; outs counts deliveries inside the
    window on which this batter himself was dismissed.
    """
    runs = 0
    outs = 0
    balls = 0
    for j in range(start, len(rows)):
        row = rows[j]
        if row["striker"] != batter or row["wides"] != 0:
            continue
        runs += row["runs_batter"]
        if row["is_wicket"] and row["player_out"] == batter:
            outs += 1
        balls += 1
        if balls >= k:
            break
    return runs, outs, balls


def build_slow(deliveries: pd.DataFrame) -> dict:
    """Build the payload for ``docs/data/slow.json``.

    See the module docstring for the exact observation, window and ``n``
    semantics (``n`` counts every qualifying batter-over observation,
    including windows with no balls faced).
    """
    totals = {name: {"runs": 0, "outs": 0, "balls": 0, "n": 0} for name in SLOW_GROUP_NAMES}
    for rows in _chase_innings_rows(deliveries):
        for group, batter, start in _innings_observations(rows):
            runs, outs, balls = _follow_window(rows, start, batter, SLOW_WINDOW_BALLS[group])
            bucket = totals[group]
            bucket["runs"] += runs
            bucket["outs"] += outs
            bucket["balls"] += balls
            bucket["n"] += 1
    groups = {}
    for name in SLOW_GROUP_NAMES:
        t = totals[name]
        groups[name] = {
            "runs_per_ball": float(t["runs"]) / float(t["balls"]) if t["balls"] else 0.0,
            "out_share": float(t["outs"]) / float(t["n"]) if t["n"] else 0.0,
            "n": int(t["n"]),
        }
    return {"groups": groups}


def _captain_candidate(rows, i, model):
    """Snapshot one slow-set-batter over start (row ``i``) of a chase."""
    row = rows[i]
    batter = row["striker"]
    runs_needed = int(row["runs_needed"])
    balls_left = int(row["legal_balls_left"])
    wickets_lost = int(row["wickets_lost"])
    p = np.asarray(
        baseline.predict(model, runs_needed, balls_left, wickets_lost),
        dtype=float,
    ).ravel()
    more_runs = 0
    more_balls = 0
    batter_out = False
    for j in range(i, len(rows)):
        later = rows[j]
        if later["striker"] == batter:
            more_runs += later["runs_batter"]
            if later["wides"] == 0:
                more_balls += 1
        if later["is_wicket"] and later["player_out"] == batter:
            batter_out = True
    last = rows[-1]
    last_needed = int(last["runs_needed"])
    last_scored = int(last["runs_total"])
    chase_won = bool(last_needed - last_scored <= 0)
    if chase_won:
        outcome = "the chase reached the target"
    else:
        outcome = f"the chase ended {last_needed - last_scored} runs short"
    state_text = "out" if batter_out else "not out"
    after = {
        "batter_more_runs": int(more_runs),
        "batter_more_balls": int(more_balls),
        "batter_out": bool(batter_out),
        "chase_won": chase_won,
        "final_text": (
            f"{batter} was {int(row['batter_runs'])} off {int(row['batter_balls'])} "
            f"at the start of over {int(row['over'])} with {runs_needed} needed from "
            f"{balls_left} balls; they added {int(more_runs)} runs off {int(more_balls)} "
            f"balls and finished {state_text}; {outcome}."
        ),
    }
    return {
        "id": str(row["match_id"]),
        "date": str(row["date"]),
        "teams": f"{row['batting_team']} vs {row['bowling_team']}",
        "venue": str(row["venue"]),
        "over": int(row["over"]),
        "runs_needed": runs_needed,
        "balls_left": balls_left,
        "wickets_lost": wickets_lost,
        "batter": batter,
        "batter_runs": int(row["batter_runs"]),
        "batter_balls": int(row["batter_balls"]),
        "partner": str(row["non_striker"]),
        "baseline_win": round(float(p[0]), 3),
        "after": after,
        # internal selection keys, stripped by _emit_captain before writing
        "_season": str(row["season"]),
        "_won": chase_won,
        "_out": bool(batter_out),
        "_rate_after": (float(more_runs) / float(more_balls)) if more_balls else 0.0,
    }


def _emit_captain(candidate):
    """Strip internal selection keys and fix the published key order."""
    return {
        "id": candidate["id"],
        "date": candidate["date"],
        "teams": candidate["teams"],
        "venue": candidate["venue"],
        "over": candidate["over"],
        "runs_needed": candidate["runs_needed"],
        "balls_left": candidate["balls_left"],
        "wickets_lost": candidate["wickets_lost"],
        "batter": candidate["batter"],
        "batter_runs": candidate["batter_runs"],
        "batter_balls": candidate["batter_balls"],
        "partner": candidate["partner"],
        "baseline_win": candidate["baseline_win"],
        "after": candidate["after"],
    }


def _pick_captains(candidates, want: int = CAPTAIN_EXAMPLES):
    """Pick ``want`` snapshots deterministically with varied outcomes.

    One snapshot per match; the outcome profile walks (won & not out),
    (won & out), (lost & out), (lost & not out), then any remaining;
    within each pool, seasons not yet published are preferred, with id/over as the final tie-break.
    """
    order = sorted((c for c in candidates if 0.25 <= c["baseline_win"] <= 0.75), key=lambda c: (c["id"], c["over"]))
    profiles = [(True, False), (True, True), (False, True), (False, False), (None, None)]
    picked = []
    used_ids = set()
    for won, out in profiles:
        if len(picked) >= want:
            break
        pool = [
            c for c in order
            if c["id"] not in used_ids and (won is None or (c["_won"] == won and c["_out"] == out))
        ]
        if not pool:
            pool = [c for c in order if c["id"] not in used_ids]
        if not pool:
            break
        used_seasons = {c["_season"] for c in picked}
        pool.sort(key=lambda c: (c["_season"] in used_seasons, c["id"], c["over"]))
        choice = pool[0]
        picked.append(choice)
        used_ids.add(choice["id"])
    return [_emit_captain(c) for c in picked]


def build_captain(deliveries: pd.DataFrame, model=None) -> list:
    """Build the payload for ``docs/data/captain.json`` (5 real chases)."""
    if model is None:
        model = baseline.fit(deliveries, sorted(deliveries["season"].unique().tolist()))
    candidates = []
    for rows in _chase_innings_rows(deliveries):
        seen_overs = set()
        for i, row in enumerate(rows):
            over = row["over"]
            if over not in seen_overs and CAPTAIN_OVER_FIRST <= over <= CAPTAIN_OVER_LAST:
                if (
                    row["batter_balls"] >= SET_MIN_BALLS
                    and 100 * row["batter_runs"] < SLOW_STRIKE_RATE * row["batter_balls"]
                ):
                    candidates.append(_captain_candidate(rows, i, model))
                    break
            seen_overs.add(over)
    return _pick_captains(candidates)


def _write_json(path: Path, payload) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")


def main() -> None:
    """Generate all five JSON files under ``docs/data/``."""
    deliveries = load_deliveries()
    df_a, df_gains = load_gate_frames()
    model = baseline.fit(deliveries, sorted(deliveries["season"].unique().tolist()))
    payloads = {
        "summary.json": build_summary(deliveries, df_a, df_gains),
        "calibration.json": build_calibration(df_a),
        "grid.json": build_grid(deliveries, model),
        "slow.json": build_slow(deliveries),
        "captain.json": build_captain(deliveries, model),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, payload in payloads.items():
        path = OUTPUT_DIR / name
        _write_json(path, payload)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
