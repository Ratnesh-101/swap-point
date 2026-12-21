import gzip
import json
import re
from collections.abc import Mapping
from pathlib import Path

import pytest

from swappoint import build, load, print_matches


_MISSING = object()


def _named_value(obj, names):
    if isinstance(names, str):
        names = (names,)
    for name in names:
        if isinstance(obj, Mapping) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            return getattr(obj, name)
    return _MISSING


def _field(obj, names):
    value = _named_value(obj, names)
    if value is _MISSING:
        raise AssertionError(f"Missing field {names!r} on {obj!r}")
    return value


def _delivery(
    *,
    batter="A batter",
    bowler="B bowler",
    non_striker="A other",
    batter_runs=0,
    extras=None,
    wickets=None,
    total=None,
):
    extras = extras or {}
    if total is None:
        total = batter_runs + sum(extras.values())
    result = {
        "batter": batter,
        "bowler": bowler,
        "non_striker": non_striker,
        "runs": {
            "batter": batter_runs,
            "extras": sum(extras.values()),
            "total": total,
        },
    }
    if extras:
        result["extras"] = extras
    if wickets:
        result["wickets"] = wickets
    return result


def _over(number, deliveries):
    return {"over": number, "deliveries": deliveries}


def _innings(team, overs, penalty_runs=None, target=None):
    result = {"team": team, "overs": overs}
    if penalty_runs is not None:
        result["penalty_runs"] = penalty_runs
    if target is not None:
        result["target"] = target
    return result


def _base_match(date="2008-04-18", season="2007/08"):
    first = _innings(
        "Alpha",
        [
            _over(
                0,
                [
                    _delivery(batter_runs=2)
                    for _ in range(6)
                ],
            )
        ],
    )
    second = _innings(
        "Beta",
        [
            _over(
                0,
                [
                    _delivery(
                        batter="B batter",
                        bowler="A bowler",
                        non_striker="B other",
                    )
                ],
            )
        ],
        target={"runs": 13, "overs": 20},
    )
    return {
        "meta": {"data_version": "1.1.0", "created": "2008-04-18", "revision": 1},
        "info": {
            "balls_per_over": 6,
            "city": "Testville",
            "dates": [date],
            "event": {"name": "Test event", "match_number": 1},
            "gender": "male",
            "match_type": "T20",
            "match_type_number": 1,
            "outcome": {"winner": "Alpha"},
            "overs": 20,
            "player_of_match": [],
            "players": {
                "Alpha": ["A batter", "A other", "A bowler"],
                "Beta": ["B batter", "B other", "B bowler"],
            },
            "registry": {"people": {}},
            "season": season,
            "team_type": "club",
            "teams": ["Alpha", "Beta"],
            "toss": {"winner": "Alpha", "decision": "bat"},
            "venue": "Test Ground",
        },
        "innings": [first, second],
    }


def _write_json(path, payload):
    path.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))
    return path


def _chase_rows(match):
    return list(build.chase_rows(match))


def _runs_and_wickets(stats):
    runs = _named_value(stats, ("runs", "total", "total_runs", "score"))
    wickets = _named_value(stats, ("wickets", "wickets_lost"))
    if runs is not _MISSING and wickets is not _MISSING:
        return runs, wickets
    if isinstance(stats, str):
        match = re.search(r"(\d+)\s*/\s*(\d+)", stats)
        if match:
            return int(match.group(1)), int(match.group(2))
    return stats[0], stats[1]


def _overs_text(innings):
    value = print_matches._overs_text(innings)
    if isinstance(value, tuple) and len(value) == 2:
        return f"{value[0]}.{value[1]}"
    if isinstance(value, float):
        return f"{value:.1f}"
    return str(value)


def _batter_lines(innings):
    lines = print_matches._chase_batter_lines(innings)
    if isinstance(lines, str):
        return lines.splitlines()
    return [
        line if isinstance(line, str) else " ".join(str(part) for part in line)
        for line in lines
    ]


def _call_print_main(raw_dir):
    last_parse_error = None
    for argv in ([str(raw_dir)], ["--raw-dir", str(raw_dir)]):
        try:
            return print_matches.main(argv)
        except SystemExit as exc:
            last_parse_error = exc
    raise AssertionError("Could not pass raw_dir to print_matches.main") from last_parse_error


def _is_legal(delivery):
    extras = delivery.get("extras") or {}
    return "wides" not in extras and "noballs" not in extras


def test_season_is_year_of_first_date_in_load_and_chase_rows(tmp_path):
    path = _write_json(tmp_path / "season.json", _base_match())

    match = load.load_match(path)
    rows = _chase_rows(match)

    assert _field(match, "season") == 2008
    assert rows
    assert {_field(row, "season") for row in rows} == {2008}


def test_chase_rows_do_not_count_wides_or_no_balls_as_legal(tmp_path):
    payload = _base_match()
    payload["innings"][1]["overs"] = [
        _over(
            0,
            [
                _delivery(
                    batter="B batter",
                    bowler="A bowler",
                    non_striker="B other",
                    extras={"wides": 1},
                ),
                _delivery(
                    batter="B batter",
                    bowler="A bowler",
                    non_striker="B other",
                    extras={"noballs": 1},
                ),
                _delivery(
                    batter="B batter",
                    bowler="A bowler",
                    non_striker="B other",
                ),
                _delivery(
                    batter="B batter",
                    bowler="A bowler",
                    non_striker="B other",
                ),
            ],
        )
    ]
    match = load.load_match(_write_json(tmp_path / "extras.json", payload))

    rows = _chase_rows(match)

    assert [_field(row, "runs_needed") for row in rows] == [13, 12, 11, 11]
    assert [
        _field(row, "legal_balls_left")
        for row in rows
    ] == [120, 120, 120, 119]


def test_print_summary_counts_pre_penalty_and_only_legal_balls():
    innings = _innings(
        "Alpha",
        [
            _over(
                0,
                [
                    _delivery(),
                    _delivery(extras={"wides": 1}),
                    _delivery(extras={"noballs": 1}),
                    _delivery(batter_runs=4),
                ],
            )
        ],
        penalty_runs={"pre": 5},
    )

    assert _runs_and_wickets(print_matches._innings_stats(innings)) == (11, 0)
    assert _overs_text(innings) == "0.2"


def test_retired_hurt_is_not_a_wicket_and_batter_ball_counts_are_correct():
    innings = _innings(
        "Alpha",
        [
            _over(
                0,
                [
                    _delivery(batter="Alice", non_striker="Bob", batter_runs=1),
                    _delivery(
                        batter="Alice",
                        non_striker="Bob",
                        extras={"wides": 1},
                    ),
                    _delivery(
                        batter="Alice",
                        non_striker="Bob",
                        batter_runs=2,
                        extras={"noballs": 1},
                    ),
                    _delivery(
                        batter="Alice",
                        non_striker="Bob",
                        wickets=[{"kind": "retired hurt", "player_out": "Alice"}],
                    ),
                ],
            ),
            _over(
                1,
                [
                    _delivery(
                        batter="Bob",
                        non_striker="A other",
                        wickets=[{"kind": "bowled", "player_out": "Bob"}],
                    ),
                    _delivery(
                        batter="Alice",
                        non_striker="A other",
                        batter_runs=4,
                    ),
                ],
            ),
        ],
    )

    assert _runs_and_wickets(print_matches._innings_stats(innings)) == (9, 1)
    assert _overs_text(innings) == "1.2"

    alice_line = next(
        line for line in _batter_lines(innings) if "Alice" in line
    )
    numbers = [int(value) for value in re.findall(r"\d+", alice_line)]
    assert 7 in numbers
    assert 4 in numbers
    assert "not out" in alice_line.lower() or "*" in alice_line


@pytest.mark.parametrize(
    ("penalty_innings", "expected"),
    [(0, 18), (1, 8)],
    ids=["first-innings-target", "chase-starting-score"],
)
def test_chase_rows_include_pre_penalty_in_first_pre_delivery_state(
    tmp_path, penalty_innings, expected
):
    payload = _base_match()
    payload["innings"][penalty_innings]["penalty_runs"] = {"pre": 5}
    if penalty_innings == 0:
        payload["innings"][1]["target"]["runs"] = 18
    match = load.load_match(_write_json(tmp_path / "penalty.json", payload))

    rows = _chase_rows(match)

    assert rows
    assert _field(rows[0], "runs_needed") == expected


@pytest.mark.parametrize(
    ("over_count", "changed_overs", "expected"),
    [
        (16, {11: 7, 15: 5}, "15.5"),
        (12, {10: 7, 11: 6}, "12.0"),
        (20, {14: 5, 19: 1}, "19.1"),
    ],
)
def test_overs_use_final_over_when_earlier_overs_are_miscounted(
    over_count, changed_overs, expected
):
    counts = [6] * over_count
    for over, count in changed_overs.items():
        counts[over] = count
    innings = _innings(
        "Alpha",
        [
            _over(number, [_delivery() for _ in range(count)])
            for number, count in enumerate(counts)
        ],
    )

    assert _overs_text(innings) == expected


@pytest.mark.parametrize(
    ("filename", "over_count", "changed_overs", "expected"),
    [
        ("1136564.json", 16, {11: 7, 15: 5}, "15.5"),
        ("335994.json", 12, {10: 7, 11: 6}, "12.0"),
        ("336015.json", 20, {14: 5, 19: 1}, "19.1"),
    ],
)
def test_known_real_matches_with_miscounted_overs(
    filename, over_count, changed_overs, expected
):
    raw_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    required = ["1136564.json", "335994.json", "336015.json"]
    if not raw_dir.is_dir() or not all((raw_dir / name).is_file() for name in required):
        pytest.skip("real raw match files are not present")

    payload = json.loads((raw_dir / filename).read_text(encoding="utf-8"))
    candidates = []
    for innings in payload["innings"]:
        overs = innings.get("overs", [])
        legal_by_over = {
            over["over"]: sum(_is_legal(delivery) for delivery in over["deliveries"])
            for over in overs
        }
        if len(overs) == over_count and all(
            legal_by_over.get(over) == count
            for over, count in changed_overs.items()
        ):
            candidates.append(innings)

    assert len(candidates) == 1
    assert _overs_text(candidates[0]) == expected


@pytest.mark.parametrize("empty", [False, True], ids=["missing", "empty"])
def test_build_rejects_unusable_raw_dir_without_touching_existing_output(
    tmp_path, empty
):
    raw_dir = tmp_path / ("empty" if empty else "missing")
    if empty:
        raw_dir.mkdir()
        (raw_dir / "notes.txt").write_text("not a match", encoding="utf-8")
    out_path = tmp_path / "chase.csv.gz"
    original = b"\x00preserved exactly\r\n\xff"
    out_path.write_bytes(original)

    with pytest.raises(FileNotFoundError):
        build.build(raw_dir, out_path)

    assert out_path.read_bytes() == original


@pytest.mark.parametrize("empty", [False, True], ids=["missing", "empty"])
def test_print_main_rejects_missing_or_empty_raw_dir(tmp_path, empty):
    raw_dir = tmp_path / ("empty" if empty else "missing")
    if empty:
        raw_dir.mkdir()

    with pytest.raises(FileNotFoundError):
        _call_print_main(raw_dir)


def test_build_is_byte_reproducible_gzip_with_unix_newlines(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    input_path = _write_json(raw_dir / "000001.json", _base_match())
    input_bytes = input_path.read_bytes()
    out_path = tmp_path / "rows.csv.gz"

    build.build(raw_dir, out_path)
    first = out_path.read_bytes()
    build.build(raw_dir, out_path)
    second = out_path.read_bytes()

    assert second == first
    assert first[:3] == b"\x1f\x8b\x08"
    assert first[4:8] == b"\x00\x00\x00\x00"
    uncompressed = gzip.decompress(first)
    assert uncompressed.endswith(b"\n")
    assert b"\r" not in uncompressed
    assert input_path.read_bytes() == input_bytes
