"""Load Cricsheet IPL match JSON into normalized match dicts."""

import json
from pathlib import Path

_RETIRED_HURT = "retired hurt"


def _innings_summary(innings: dict) -> dict:
    runs = 0
    wickets = 0
    legal_balls = 0
    for over in innings.get("overs", []):
        for delivery in over.get("deliveries", []):
            runs += delivery.get("runs", {}).get("total", 0)
            extras = delivery.get("extras") or {}
            if "wides" not in extras and "noballs" not in extras:
                legal_balls += 1
            for wicket in delivery.get("wickets") or []:
                if wicket.get("kind") != _RETIRED_HURT:
                    wickets += 1
    penalty = innings.get("penalty_runs") or {}
    runs += sum(penalty.values())
    return {
        "team": innings.get("team", ""),
        "runs": runs,
        "wickets": wickets,
        "legal_balls": legal_balls,
        "target": innings.get("target"),
    }


def load_match(path: str | Path) -> dict:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    info = data.get("info", {})
    date = str(info["dates"][0])
    innings = [inn for inn in data.get("innings", []) if not inn.get("super_over")]
    summaries = [_innings_summary(inn) for inn in innings]
    return {
        "match_id": path.stem,
        "date": date,
        "season": int(date[:4]),
        "venue": info.get("venue", ""),
        "teams": info.get("teams", []),
        "outcome": info.get("outcome", {}),
        "info": info,
        "innings": innings,
        "summaries": summaries,
        "first_innings": summaries[0] if summaries else None,
        "second_innings": summaries[1] if len(summaries) > 1 else None,
    }


def exclusion_reason(match: dict) -> str | None:
    outcome = match.get("outcome") or {}
    result = outcome.get("result")
    if result == "no result":
        return "no_result"
    if result == "tie":
        return "tie"
    if outcome.get("method") == "D/L":
        return "dl"
    innings = match.get("innings") or []
    if len(innings) < 2:
        return "fewer_than_2_innings"
    target = innings[1].get("target") or {}
    if target.get("overs") != 20:
        return "shortened_target"
    return None
