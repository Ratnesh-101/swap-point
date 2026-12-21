"""Scorecards for a seeded, season-spread sample of included matches."""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

from swappoint.load import exclusion_reason, load_match


def _flat_deliveries(innings: dict) -> list[dict]:
    return [d for over in innings.get("overs", []) for d in over.get("deliveries", [])]


def _regular_innings(match: dict) -> list[dict]:
    return [inn for inn in match.get("innings", []) if not inn.get("super_over")]


def _has_retired_out(match: dict) -> bool:
    for innings in _regular_innings(match):
        for d in _flat_deliveries(innings):
            if any(w.get("kind") == "retired out" for w in d.get("wickets") or []):
                return True
    return False


def _is_legal(delivery: dict) -> bool:
    extras = delivery.get("extras") or {}
    return "wides" not in extras and "noballs" not in extras


def _over_legal_count(over: dict) -> int:
    return sum(1 for d in over.get("deliveries", []) if _is_legal(d))


def _miscounted_overs(overs: list[dict]) -> dict[str, dict]:
    # Overs recorded with more than six legal deliveries.
    counts: dict[str, dict] = {}
    for idx, over in enumerate(overs):
        legal = _over_legal_count(over)
        if legal > 6:
            counts[str(over.get("over", idx))] = {"balls": legal}
    return counts


def _overs_text(innings: dict) -> str:
    overs = innings.get("overs") or []
    if not overs:
        return "0.0"
    miscounted_overs = _miscounted_overs(overs)
    last_over = overs[-1]
    last_legal = _over_legal_count(last_over)
    miscounted = miscounted_overs.get(str(last_over.get("over", len(overs) - 1)))
    completed_target = int(miscounted["balls"]) if miscounted and "balls" in miscounted else 6
    if last_legal >= completed_target:
        completed_overs, balls = len(overs), 0
    else:
        completed_overs, balls = len(overs) - 1, last_legal
    return f"{completed_overs}.{balls}"


def _innings_stats(innings: dict) -> tuple[int, int, int]:
    total = wickets = legal = 0
    for d in _flat_deliveries(innings):
        total += d["runs"]["total"]
        if _is_legal(d):
            legal += 1
        wickets += sum(1 for w in d.get("wickets") or [] if w.get("kind") != "retired hurt")
    penalty = innings.get("penalty_runs") or {}
    total += sum(int(v) for v in penalty.values())
    return total, wickets, legal


def _result_text(outcome: dict) -> str:
    winner = outcome.get("winner")
    by = outcome.get("by") or {}
    if winner and "runs" in by:
        return f"{winner} won by {by['runs']} runs"
    if winner and "wickets" in by:
        return f"{winner} won by {by['wickets']} wickets"
    if winner:
        return f"{winner} won"
    return str(outcome.get("result") or "unknown result")


def _final_status(outs: list[tuple[int, str]], deliveries: list[dict], name: str) -> str:
    if not outs:
        return "not out"
    idx, kind = outs[-1]
    if kind != "retired hurt":
        return kind
    for d in deliveries[idx + 1:]:
        if d.get("batter") == name or d.get("non_striker") == name:
            return "not out"
    return "retired hurt"


def _chase_batter_lines(innings: dict) -> list[str]:
    deliveries = _flat_deliveries(innings)
    stats: dict[str, dict] = {}
    order: list[str] = []
    for idx, d in enumerate(deliveries):
        for name in (d.get("batter"), d.get("non_striker")):
            if name and name not in stats:
                stats[name] = {"runs": 0, "balls": 0, "outs": []}
                order.append(name)
        batter = d.get("batter")
        if batter not in stats:
            continue
        if "wides" not in (d.get("extras") or {}):
            stats[batter]["balls"] += 1
        stats[batter]["runs"] += d["runs"]["batter"]
        for w in d.get("wickets") or []:
            out = w.get("player_out")
            if out in stats:
                stats[out]["outs"].append((idx, w.get("kind") or "out"))
    lines = []
    for name in order:
        s = stats[name]
        status = _final_status(s["outs"], deliveries, name)
        lines.append(f"  {name} {s['runs']}({s['balls']}) {status}")
    return lines


def _record(path: Path, match: dict) -> dict:
    info = match.get("info", {})
    date = str((info.get("dates") or ["unknown"])[0])
    return {
        "match_id": path.stem,
        "date": date,
        "season": str(info.get("season") or date[:4]),
        "match": match,
    }


def _select(records: list[dict], n: int, seed: int) -> list[dict]:
    if n <= 0 or not records:
        return []
    rng = random.Random(seed)
    picked: list[dict] = []
    taken: set[str] = set()

    def take(rec: dict) -> None:
        if rec["match_id"] not in taken:
            taken.add(rec["match_id"])
            picked.append(rec)

    retired_out = [r for r in records if _has_retired_out(r["match"])]
    for rec in rng.sample(retired_out, min(3, len(retired_out), n)):
        take(rec)

    seasons: dict[str, list[dict]] = {}
    for rec in records:
        seasons.setdefault(rec["season"], []).append(rec)
    season_names = sorted(seasons)
    rng.shuffle(season_names)
    for season in season_names:
        if len(picked) >= n:
            break
        if any(r["season"] == season for r in picked):
            continue
        pool = [r for r in seasons[season] if r["match_id"] not in taken]
        if pool:
            take(rng.choice(pool))

    leftovers = [r for r in records if r["match_id"] not in taken]
    if len(picked) < n and leftovers:
        for rec in rng.sample(leftovers, min(n - len(picked), len(leftovers))):
            take(rec)

    picked.sort(key=lambda r: (r["date"], r["match_id"]))
    return picked


def _print_match(rec: dict) -> None:
    match = rec["match"]
    info = match.get("info", {})
    print(f"=== {rec['date']}  {info.get('venue', 'unknown venue')}  [{rec['match_id']}] ===")
    innings_list = _regular_innings(match)[:2]
    for i, innings in enumerate(innings_list, 1):
        total, wickets, _ = _innings_stats(innings)
        print(f"Innings {i}: {innings.get('team', 'unknown')} {total}/{wickets} ({_overs_text(innings)})")
    print(f"Result: {_result_text(info.get('outcome') or {})}")
    if len(innings_list) >= 2:
        print("Chase batters:")
        for line in _chase_batter_lines(innings_list[1]):
            print(line)
    print()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print scorecards for a seeded sample of matches.")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--raw-dir", default="data/raw")
    args = parser.parse_args(argv)

    raw_dir = Path(args.raw_dir)
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"raw directory not found or not a directory: {raw_dir}")
    paths = sorted(raw_dir.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"no .json files found in raw directory: {raw_dir}")

    included: list[dict] = []
    excluded: Counter[str] = Counter()
    for path in paths:
        match = load_match(path)
        reason = exclusion_reason(match)
        if reason:
            excluded[reason] += 1
        else:
            included.append(_record(path, match))

    print(f"Included matches: {len(included)}")
    print(f"Excluded matches: {sum(excluded.values())}")
    for reason in sorted(excluded):
        print(f"  {reason}: {excluded[reason]}")
    print()

    selected = _select(included, args.n, args.seed)
    print(f"Sampled {len(selected)} of {len(included)} included matches (seed={args.seed})")
    print()
    for rec in selected:
        _print_match(rec)


if __name__ == "__main__":
    main()
