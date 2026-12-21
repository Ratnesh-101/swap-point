from pathlib import Path

import pytest

from swappoint.load import exclusion_reason, load_match

RAW_DIR = Path("data/raw")
JSON_PATHS = sorted(RAW_DIR.glob("*.json")) if RAW_DIR.is_dir() else []

pytestmark = pytest.mark.skipif(
    not JSON_PATHS,
    reason="data/raw does not exist or contains no *.json files",
)


def _invariant_problems(match):
    problems = []
    first = match["first_innings"]
    second = match["second_innings"]
    target_runs = second["target"]["runs"]

    if target_runs != first["runs"] + 1:
        problems.append(
            f"second_innings target.runs={target_runs} != "
            f"first_innings.runs={first['runs']} + 1"
        )

    outcome = match.get("outcome") or {}
    by = outcome.get("by") or {}

    if outcome.get("winner") and "wickets" in by:
        if second["runs"] < target_runs:
            problems.append(
                f"won by wickets but second_innings.runs={second['runs']} < "
                f"target.runs={target_runs}"
            )
        expected_wickets = 10 - second["wickets"]
        if by["wickets"] != expected_wickets:
            problems.append(
                f"outcome.by.wickets={by['wickets']} != "
                f"10 - second_innings.wickets={second['wickets']} (expected {expected_wickets})"
            )

    if outcome.get("winner") and "runs" in by:
        expected_runs = target_runs - 1 - second["runs"]
        if by["runs"] != expected_runs:
            problems.append(
                f"outcome.by.runs={by['runs']} != "
                f"target.runs={target_runs} - 1 - second_innings.runs={second['runs']} "
                f"(expected {expected_runs})"
            )

    return problems


def test_included_matches_invariants():
    failures = {}

    for path in JSON_PATHS:
        try:
            match = load_match(path)
            reason = exclusion_reason(match)
            if reason is not None:
                continue
            problems = _invariant_problems(match)
        except Exception as exc:
            failures[path.name] = [f"failed to load/evaluate match: {exc!r}"]
            continue
        if problems:
            failures[str(match.get("match_id") or path.stem)] = problems

    if failures:
        lines = [f"{len(failures)} included match(es) with invariant mismatches:"]
        for match_id, problems in failures.items():
            lines.append(f"- {match_id}:")
            lines.extend(f"    * {problem}" for problem in problems)
        pytest.fail("\n".join(lines))
