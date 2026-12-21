"""Build the second-innings delivery table from raw match JSON files."""

import gzip
import io
from pathlib import Path

import pandas as pd

from . import load

COLUMNS = [
    "match_id", "date", "season", "venue", "batting_team", "bowling_team",
    "over", "ball_seq", "striker", "non_striker", "bowler",
    "runs_batter", "runs_extras", "runs_total",
    "wides", "noballs", "byes", "legbyes", "penalty",
    "legal", "wicket_type", "player_out", "is_wicket",
    "target", "runs_needed", "legal_balls_left", "wickets_lost",
    "batter_runs", "batter_balls", "next_batter",
]


def _pre_penalty(innings: dict) -> int:
    raw = innings.get("penalty_runs", {}).get("pre", 0)
    if isinstance(raw, dict):
        return sum(int(v) for v in raw.values())
    return int(raw or 0)


def chase_rows(match: dict) -> list[dict]:
    if load.exclusion_reason(match) is not None:
        return []
    info = match.get("info", {})
    innings_all = [inn for inn in match.get("innings") or [] if not inn.get("super_over")]
    if len(innings_all) < 2:
        return []
    first, second = innings_all[0], innings_all[1]

    dates = info.get("dates") or []
    date = str(dates[0]) if dates else ""
    season = int(str(dates[0])[:4]) if dates else 0
    venue = info.get("venue", "")
    batting_team = second.get("team", "")
    first_team = first.get("team", "")
    if first_team and first_team != batting_team:
        bowling_team = first_team
    else:
        bowling_team = next((t for t in info.get("teams", []) if t != batting_team), "")

    target_info = second.get("target") or {}
    target_runs = int(target_info.get("runs", 0))
    target_balls = int(target_info.get("overs", 20)) * 6
    penalty = _pre_penalty(second)

    flat: list[tuple[int, int, dict]] = []
    for oi, over_obj in enumerate(second.get("overs") or []):
        over_num = int(over_obj.get("over", oi)) + 1
        for bi, delivery in enumerate(over_obj.get("deliveries") or []):
            flat.append((over_num, bi + 1, delivery))

    first_seen: dict[str, int] = {}
    order: list[str] = []
    for i, (_, _, delivery) in enumerate(flat):
        for player in (delivery.get("batter", ""), delivery.get("non_striker", "")):
            if player and player not in first_seen:
                first_seen[player] = i
                order.append(player)

    def next_batter(i: int) -> str:
        for player in order:
            if first_seen[player] > i:
                return player
        return ""

    match_id = match.get("match_id") or match.get("file_stem") or ""
    rows: list[dict] = []
    # State carried across the innings; every state column is pre-delivery.
    runs_so_far = penalty
    legal_balls = 0
    wickets_lost = 0
    batter_runs: dict[str, int] = {}
    batter_balls: dict[str, int] = {}

    for i, (over_num, ball_seq, delivery) in enumerate(flat):
        striker = delivery.get("batter", "")
        runs = delivery.get("runs") or {}
        extras = delivery.get("extras") or {}
        wides = int(extras.get("wides", 0))
        noballs = int(extras.get("noballs", 0))
        wickets = delivery.get("wickets") or []
        real_wickets = [w for w in wickets if w.get("kind") != "retired hurt"]

        rows.append({
            "match_id": match_id,
            "date": date,
            "season": season,
            "venue": venue,
            "batting_team": batting_team,
            "bowling_team": bowling_team,
            "over": over_num,
            "ball_seq": ball_seq,
            "striker": striker,
            "non_striker": delivery.get("non_striker", ""),
            "bowler": delivery.get("bowler", ""),
            "runs_batter": int(runs.get("batter", 0)),
            "runs_extras": int(runs.get("extras", 0)),
            "runs_total": int(runs.get("total", 0)),
            "wides": wides,
            "noballs": noballs,
            "byes": int(extras.get("byes", 0)),
            "legbyes": int(extras.get("legbyes", 0)),
            "penalty": int(extras.get("penalty", 0)),
            "legal": wides == 0 and noballs == 0,
            "wicket_type": ";".join(w.get("kind", "") for w in wickets),
            "player_out": (real_wickets or wickets or [{}])[0].get("player_out", ""),
            "is_wicket": bool(real_wickets),
            "target": target_runs,
            "runs_needed": target_runs - runs_so_far,
            "legal_balls_left": max(target_balls - legal_balls, 1),
            "wickets_lost": wickets_lost,
            "batter_runs": batter_runs.get(striker, 0),
            "batter_balls": batter_balls.get(striker, 0),
            "next_batter": next_batter(i),
        })

        batter_runs[striker] = batter_runs.get(striker, 0) + int(runs.get("batter", 0))
        if wides == 0:
            batter_balls[striker] = batter_balls.get(striker, 0) + 1
        runs_so_far += int(runs.get("total", 0))
        if wides == 0 and noballs == 0:
            legal_balls += 1
        wickets_lost += len(real_wickets)

    return rows


def build(raw_dir: str = "data/raw", out_path: str = "data/processed/deliveries.csv.gz") -> pd.DataFrame:
    raw = Path(raw_dir)
    if not raw.exists():
        raise FileNotFoundError(f"raw_dir does not exist: {raw_dir}")
    if not raw.is_dir():
        raise FileNotFoundError(f"raw_dir is not a directory: {raw_dir}")
    paths = sorted(raw.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"no *.json files found in raw_dir: {raw_dir}")

    rows: list[dict] = []
    included = 0
    excluded = 0
    for path in paths:
        match = load.load_match(path)
        if load.exclusion_reason(match) is not None:
            excluded += 1
            continue
        included += 1
        for row in chase_rows(match):
            row["match_id"] = path.stem
            rows.append(row)

    frame = pd.DataFrame(rows, columns=COLUMNS)
    frame = frame.sort_values(by=["date", "match_id"], kind="mergesort").reset_index(drop=True)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # mtime=0 pins the gzip header timestamp so identical inputs yield identical bytes.
    with gzip.GzipFile(out, "wb", mtime=0) as gz:
        with io.TextIOWrapper(gz, encoding="utf-8", newline="") as text:
            frame.to_csv(text, index=False, lineterminator="\n")

    frame.attrs["matches_included"] = included
    frame.attrs["matches_excluded"] = excluded
    return frame


if __name__ == "__main__":
    frame = build()
    print(f"matches included: {frame.attrs.get('matches_included', 0)}")
    print(f"matches excluded: {frame.attrs.get('matches_excluded', 0)}")
    print(f"rows written: {len(frame)}")
