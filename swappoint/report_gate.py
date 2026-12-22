"""Write GATE.md (project root) from a finished gate run (SP2c).

Usage: python -m swappoint.report_gate [--run data/out/gate_run]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from swappoint import gate

SEASONS = list(range(2008, 2027))
N_REPS = 10
SKILL_ALLOWANCE = 0.005
CAL5_LIMIT = 0.04
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"match_id": str})


def _load_true_nonpos(path: Path) -> pd.Series:
    # Mirrors how swappoint/null.py writes true_nonpos.csv.
    frame = pd.read_csv(path, dtype={"match_id": str}, keep_default_na=False)
    column = frame["true_nonpos"]
    if not pd.api.types.is_bool_dtype(column):
        column = column.astype(str).str.strip().str.lower().isin(("true", "t", "yes", "1", "1.0"))
    return pd.Series(
        column.to_numpy(dtype=bool),
        index=pd.Index(frame["match_id"].astype(str), name="match_id"),
        dtype=bool,
        name="true_nonpos",
    )


def _load_nulls(run: Path) -> list[tuple[pd.Series, pd.Series]]:
    nulls = []
    for rep in range(N_REPS):
        rep_dir = run / "null" / f"rep_{rep:02d}"
        gains = _read(rep_dir / "gains.csv")
        flags = gate.flags(gains)
        flags = pd.Series(
            flags.to_numpy(dtype=bool),
            index=pd.Index(flags.index.astype(str), name="match_id"),
            dtype=bool,
            name="flag",
        )
        order = pd.Index(gains["match_id"].astype(str).unique(), name="match_id")
        true_nonpos = _load_true_nonpos(rep_dir / "true_nonpos.csv").reindex(order)
        nulls.append((flags, true_nonpos.fillna(True).astype(bool)))
    return nulls


def _check_finished(run: Path) -> None:
    if not run.is_dir():
        print(f"error: run directory not found: {run}", file=sys.stderr)
        raise SystemExit(1)
    expected = []
    for season in SEASONS:
        season_dir = run / "real" / str(season)
        expected += [season_dir / "DONE", season_dir / "gate_a.csv", season_dir / "gains.csv"]
    for rep in range(N_REPS):
        rep_dir = run / "null" / f"rep_{rep:02d}"
        expected += [rep_dir / "DONE", rep_dir / "true_nonpos.csv", rep_dir / "gains.csv"]
    missing = [str(p) for p in expected if not p.exists()]
    if missing:
        shown = ", ".join(missing[:10])
        print(
            f"error: run {run} is not finished: {len(missing)} required file(s) missing "
            f"(need all 19 seasons 2008..2026 with DONE and 10 null copies): {shown}",
            file=sys.stderr,
        )
        raise SystemExit(1)


def _fmt(x) -> str:
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, float):
        return f"{x:.6f}"
    return str(x)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write GATE.md from a finished gate run.")
    parser.add_argument("--run", default="data/out/gate_run", help="finished gate run directory")
    args = parser.parse_args()
    run = Path(args.run)

    _check_finished(run)

    gate_a_frames, gains_frames = [], []
    for season in SEASONS:
        season_dir = run / "real" / str(season)
        gate_a_frames.append(_read(season_dir / "gate_a.csv"))
        gains_frames.append(_read(season_dir / "gains.csv"))
    df_a = pd.concat(gate_a_frames, ignore_index=True)
    df_gains = pd.concat(gains_frames, ignore_index=True)

    if not {"match_id", "season", "p_model", "p_base", "won"}.issubset(df_a.columns) or not {
        "match_id",
        "gain",
        "p5",
        "over",
    }.issubset(df_gains.columns):
        print("error: unexpected columns in gate_a.csv/gains.csv", file=sys.stderr)
        raise SystemExit(1)

    nulls = _load_nulls(run)

    ga = gate.gate_a(df_a[["match_id", "season", "p_model", "p_base", "won"]])
    real_flags = gate.flags(df_gains)
    real_flags_first = gate.flags_first(df_gains)
    gb = gate.gate_b(real_flags, nulls)

    n_innings = int(len(df_a))
    n_matches = int(df_a["match_id"].nunique())
    n_points = int(len(df_gains))
    first_rate = float(real_flags_first.mean())
    first_flagged = int(real_flags_first.sum())
    n_match_universe = int(len(real_flags))

    a_pass, b_pass = bool(ga["pass"]), bool(gb["pass"])
    delta = float(ga["brier_model"]) - float(ga["brier_base"])

    if a_pass and b_pass:
        headline = "SwapPoint gate report: both gates PASS"
        outcome = "Both gates pass. Fixed rule: continue — build the site."
    elif a_pass:
        headline = "Retiring out is mostly a myth"
        outcome = (
            "Gate A passed but Gate B failed: the real flag rate is not distinguishable "
            "from the pooled null. Fixed rule: headline 'Retiring out is mostly a myth' — "
            "continue, with no claim of a real edge."
        )
    else:
        broken = []
        if delta > SKILL_ALLOWANCE:
            broken.append(
                f"Brier skill delta {delta:.6f} exceeds the {SKILL_ALLOWANCE} allowance"
            )
        if float(ga["cal5"]) > CAL5_LIMIT:
            broken.append(f"cal5 {float(ga['cal5']):.6f} exceeds the {CAL5_LIMIT} limit")
        headline = "Gate A FAILED — do not build the site"
        outcome = "Gate A failed: " + "; ".join(broken) + ". Fixed rule: do not build the site."

    post = ga["post2023"]
    lines = [f"# {headline}", "", f"Run: `{run}`", ""]
    lines += [
        "## Gate A — innings-weighted Brier skill and calibration",
        "",
        f"Verdict: **{'PASS' if a_pass else 'FAIL'}**",
        "",
        f"- Brier (model): {_fmt(float(ga['brier_model']))}",
        f"- Brier (baseline): {_fmt(float(ga['brier_base']))}",
        f"- Skill delta (model - baseline, allowance {SKILL_ALLOWANCE}): {_fmt(delta)}",
        f"- cal5 (limit {CAL5_LIMIT}): {_fmt(float(ga['cal5']))}",
        f"- cal10: {_fmt(float(ga['cal10']))}",
    ]
    if post is None:
        lines.append("- Post-2023 slice: empty (no eligible innings from 2023 on)")
    else:
        lines += [
            "- Post-2023 slice (reported with its noise level; no separate pass mark):",
            f"  - Brier (model): {_fmt(float(post['brier_model']))}",
            f"  - Brier (baseline): {_fmt(float(post['brier_base']))}",
            f"  - cal5: {_fmt(float(post['cal5']))}",
            f"  - cal10: {_fmt(float(post['cal10']))}",
            f"  - cal5 bootstrap SE: {_fmt(float(post['cal5_se']))}",
        ]
    lines += [
        f"- Eligible innings: {n_matches}",
        f"- Decision points: {n_points}",
        f"- First-point-only flag rate: {_fmt(first_rate)} "
        f"({first_flagged} of {n_match_universe} matches)",
        "",
        "## Gate B — real flag rate vs pooled null",
        "",
        f"Verdict: **{'PASS' if b_pass else 'FAIL'}**",
        "",
        f"- Real per-match flag rate: {_fmt(float(gb['rate']))}",
        f"- Pooled null flag rate: {_fmt(float(gb['null_rate']))}",
        f"- Informative null: {_fmt(bool(gb['informative']))}",
        f"- False claim share: {_fmt(float(gb['false_claim_share']))}",
        f"- Null copies: {N_REPS}",
        "",
        "## Decision",
        "",
        f"- Gate A: {'PASS' if a_pass else 'FAIL'}",
        f"- Gate B: {'PASS' if b_pass else 'FAIL'}",
        "- Fixed rule: both pass -> continue; only Gate B fails -> headline "
        "'Retiring out is mostly a myth' and continue; Gate A fails -> do not build the site.",
        "",
        outcome,
        "",
        "Nothing was tuned: every threshold and rule above was fixed before the run. "
        "This report waits for the owner's go-ahead.",
        "",
    ]

    out_path = PROJECT_ROOT / "GATE.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
