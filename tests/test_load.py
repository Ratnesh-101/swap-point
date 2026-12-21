import json

import pandas as pd
import pytest

from swappoint.build import build as build_dataset, chase_rows
from swappoint.load import exclusion_reason, load_match


EXPECTED_COLUMNS = [
    "match_id",
    "date",
    "season",
    "venue",
    "batting_team",
    "bowling_team",
    "over",
    "ball_seq",
    "striker",
    "non_striker",
    "bowler",
    "runs_batter",
    "runs_extras",
    "runs_total",
    "wides",
    "noballs",
    "byes",
    "legbyes",
    "penalty",
    "legal",
    "wicket_type",
    "player_out",
    "is_wicket",
    "target",
    "runs_needed",
    "legal_balls_left",
    "wickets_lost",
    "batter_runs",
    "batter_balls",
    "next_batter",
]


def delivery(
    batter="Y1",
    non_striker="Y2",
    bowler="X1",
    runs=0,
    extras=None,
    wickets=None,
):
    extras = extras or {}
    result = {
        "batter": batter,
        "non_striker": non_striker,
        "bowler": bowler,
        "runs": {
            "batter": runs,
            "extras": sum(extras.values()),
            "total": runs + sum(extras.values()),
        },
    }
    if extras:
        result["extras"] = extras
    if wickets:
        result["wickets"] = wickets
    return result


def make_innings(team, deliveries, target=None, super_over=False):
    deliveries = list(deliveries)
    result = {
        "team": team,
        "overs": [
            {"over": index, "deliveries": deliveries[start : start + 6]}
            for index, start in enumerate(range(0, len(deliveries), 6))
        ],
    }
    if target is not None:
        result["target"] = dict(target)
    if super_over:
        result["super_over"] = True
    return result


def raw_match(
    *,
    date="2020-01-01",
    dates=None,
    season="2020",
    teams=("Alpha", "Bravo"),
):
    first_team, second_team = teams
    return {
        "meta": {"data_version": "1.0.0"},
        "info": {
            "dates": list(dates) if dates is not None else [date],
            "season": season,
            "venue": "Test Ground",
            "teams": list(teams),
            "match_type": "T20",
            "overs": 20,
            "outcome": {"winner": second_team},
        },
        "innings": [
            make_innings(first_team, [delivery(runs=1)]),
            make_innings(
                second_team,
                [delivery()],
                target={"runs": 2, "overs": 20},
            ),
        ],
    }


def chase_match(deliveries, target=None):
    target = target or {"runs": 20, "overs": 20}
    data = raw_match()
    data["innings"][0] = make_innings(
        "Alpha", [delivery(runs=target["runs"] - 1)]
    )
    data["innings"][1] = make_innings("Bravo", deliveries, target=target)
    return data


def write_json(directory, match_id, data):
    path = directory / f"{match_id}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def load_chase(tmp_path, deliveries, target=None):
    path = write_json(tmp_path, "chase", chase_match(deliveries, target))
    return load_match(path)


@pytest.mark.parametrize(
    "season_label,date,expected",
    [
        ("2007/08", "2008-05-24", 2008),
        ("2009/10", "2010-03-12", 2010),
        ("2020/21", "2020-09-19", 2020),
    ],
)
def test_season_labels(tmp_path, season_label, date, expected):
    data = raw_match(season=season_label, date=date)
    match = load_match(write_json(tmp_path, "season", data))
    assert match["season"] == expected
    assert str(match["date"]) == date


def test_multi_date_match_uses_first_date(tmp_path):
    dates = ["2008-05-23", "2008-05-24"]
    data = raw_match(season="2007/08", dates=dates)
    match = load_match(write_json(tmp_path, "335982", data))
    assert str(match["date"]) == "2008-05-23"
    assert match["season"] == 2008
    assert match["match_id"] == "335982"


def test_super_overs_are_removed_from_loaded_innings(tmp_path):
    data = raw_match()
    data["innings"].extend(
        [
            make_innings("Alpha", [delivery()], super_over=True),
            make_innings("Bravo", [delivery()], super_over=True),
        ]
    )
    match = load_match(write_json(tmp_path, "super-overs", data))
    assert len(match["innings"]) == 2
    assert all(not innings.get("super_over", False) for innings in match["innings"])


def test_golden_state_for_wides_and_no_balls(tmp_path):
    deliveries = [
        delivery(),
        delivery(extras={"wides": 2}),
        delivery(extras={"noballs": 1}),
        delivery(),
    ]
    rows = chase_rows(load_chase(tmp_path, deliveries))

    assert len(rows) == 4
    assert [bool(row["legal"]) for row in rows] == [True, False, False, True]
    # Swap Point rows carry the state BEFORE the delivery.
    assert [row["runs_needed"] for row in rows] == [20, 20, 18, 17]
    assert [row["legal_balls_left"] for row in rows] == [120, 119, 119, 119]
    assert [row["batter_balls"] for row in rows] == [0, 1, 1, 2]
    assert [row["batter_runs"] for row in rows] == [0, 0, 0, 0]
    assert rows[1]["wides"] == 2
    assert rows[2]["noballs"] == 1


def test_byes_legbyes_and_penalty_are_legal_and_not_batter_runs(tmp_path):
    deliveries = [
        delivery(extras={"byes": 2}),
        delivery(extras={"legbyes": 3}),
        delivery(extras={"penalty": 5}),
    ]
    rows = chase_rows(load_chase(tmp_path, deliveries))

    assert all(bool(row["legal"]) for row in rows)
    # State BEFORE each delivery: batter_balls and runs_needed lag one delivery behind.
    assert [row["batter_balls"] for row in rows] == [0, 1, 2]
    assert [row["runs_batter"] for row in rows] == [0, 0, 0]
    assert [row["batter_runs"] for row in rows] == [0, 0, 0]
    assert [row["runs_needed"] for row in rows] == [20, 18, 15]
    assert [row["byes"] for row in rows] == [2, 0, 0]
    assert [row["legbyes"] for row in rows] == [0, 3, 0]
    assert [row["penalty"] for row in rows] == [0, 0, 5]


def test_retired_hurt_is_not_a_wicket_and_return_preserves_stats(tmp_path):
    deliveries = [
        delivery(batter="Y1", non_striker="Y2", runs=2),
        delivery(
            batter="Y1",
            non_striker="Y2",
            wickets=[{"kind": "retired hurt", "player_out": "Y2"}],
        ),
        delivery(
            batter="Y1",
            non_striker="Y3",
            wickets=[{"kind": "retired hurt", "player_out": "Y1"}],
        ),
        delivery(batter="Y4", non_striker="Y3"),
        delivery(batter="Y1", non_striker="Y3", runs=1),
        delivery(batter="Y1", non_striker="Y3", runs=1),
    ]
    match = load_chase(tmp_path, deliveries)
    rows = chase_rows(match)

    assert deliveries[1]["non_striker"] == "Y2"
    assert not any(bool(row["is_wicket"]) for row in rows)
    assert {row["wickets_lost"] for row in rows} == {0}
    assert match["summaries"][1]["wickets"] == 0
    # rows[4] is the PRE-delivery state: Y1 has 2 runs off 3 balls so far.
    assert rows[4]["striker"] == "Y1"
    assert rows[4]["batter_runs"] == 2
    assert rows[4]["batter_balls"] == 3
    # The appended 6th delivery adds rows[5], exposing Y1's stats
    # after the 5th delivery: 3 runs off 4 balls.
    assert rows[5]["striker"] == "Y1"
    assert rows[5]["batter_runs"] == 3
    assert rows[5]["batter_balls"] == 4
    assert rows[3]["next_batter"] == ""
    assert rows[4]["next_batter"] == ""
    assert rows[5]["next_batter"] == ""


def test_retired_out_is_a_wicket_even_for_non_striker(tmp_path):
    deliveries = [
        delivery(
            batter="Y1",
            non_striker="Y2",
            wickets=[{"kind": "retired out", "player_out": "Y2"}],
        ),
        delivery(),
    ]
    match = load_chase(tmp_path, deliveries)
    rows = chase_rows(match)

    assert bool(rows[0]["is_wicket"])
    # wickets_lost is the count BEFORE the delivery: row 0 shows 0,
    # and the appended row 1 shows the wicket taken on delivery 1.
    assert rows[0]["wickets_lost"] == 0
    assert rows[1]["wickets_lost"] == 1
    assert match["summaries"][1]["wickets"] == 1


@pytest.mark.parametrize(
    "wickets,expected_lost",
    [
        (
            [
                {"kind": "retired hurt", "player_out": "Y2"},
                {"kind": "run out", "player_out": "Y1"},
            ],
            1,
        ),
        (
            [
                {"kind": "run out", "player_out": "Y1"},
                {"kind": "run out", "player_out": "Y2"},
            ],
            2,
        ),
    ],
    ids=["mixed-wickets", "double-run-out"],
)
def test_mixed_and_multiple_wickets(tmp_path, wickets, expected_lost):
    match = load_chase(tmp_path, [delivery(wickets=wickets), delivery()])
    rows = chase_rows(match)

    assert bool(rows[0]["is_wicket"])
    # wickets_lost is the count BEFORE the delivery: row 0 shows 0,
    # and the appended row 1 shows the wickets taken on delivery 1.
    assert rows[0]["wickets_lost"] == 0
    assert rows[1]["wickets_lost"] == expected_lost
    assert match["summaries"][1]["wickets"] == expected_lost


def test_next_batter_uses_only_future_first_batting_appearances(tmp_path):
    deliveries = [
        delivery(batter="Y1", non_striker="Y2", bowler="X1"),
        delivery(batter="Y1", non_striker="Y2", bowler="X2"),
        delivery(batter="Y1", non_striker="Y3", bowler="X3"),
        delivery(batter="Y4", non_striker="Y3", bowler="X4"),
        delivery(batter="Y4", non_striker="Y3", bowler="X5"),
    ]
    rows = chase_rows(load_chase(tmp_path, deliveries))

    assert [row["next_batter"] for row in rows] == ["Y3", "Y3", "Y4", "", ""]


def test_legal_balls_left_floor_with_miscounted_overs(tmp_path):
    rows = chase_rows(load_chase(tmp_path, [delivery() for _ in range(122)]))

    assert len(rows) == 122
    assert [row["legal_balls_left"] for row in rows[119:]] == [1, 1, 1]
    assert all(row["legal_balls_left"] >= 1 for row in rows)


def test_all_exclusion_reasons(tmp_path):
    no_result = raw_match()
    no_result["info"]["outcome"] = {"result": "no result"}
    match = load_match(write_json(tmp_path, "no-result", no_result))
    assert exclusion_reason(match) == "no_result"

    tie = raw_match()
    tie["info"]["outcome"] = {
        "result": "tie",
        "winner": "Bravo",
        "method": "Super Over",
    }
    tie["innings"].append(
        make_innings("Alpha", [delivery()], super_over=True)
    )
    match = load_match(write_json(tmp_path, "tie", tie))
    assert exclusion_reason(match) == "tie"

    dl = raw_match()
    dl["info"]["outcome"]["method"] = "D/L"
    match = load_match(write_json(tmp_path, "dl", dl))
    assert exclusion_reason(match) == "dl"

    fewer = raw_match()
    fewer["innings"] = [
        fewer["innings"][0],
        make_innings("Bravo", [delivery()], super_over=True),
    ]
    match = load_match(write_json(tmp_path, "fewer", fewer))
    assert len(match["innings"]) == 1
    assert exclusion_reason(match) == "fewer_than_2_innings"

    shortened = raw_match()
    shortened["innings"][1]["target"]["overs"] = 15
    match = load_match(write_json(tmp_path, "shortened", shortened))
    assert exclusion_reason(match) == "shortened_target"

    missing_target = raw_match()
    missing_target["innings"][1].pop("target")
    match = load_match(write_json(tmp_path, "missing-target", missing_target))
    assert exclusion_reason(match) == "shortened_target"

    valid = load_match(write_json(tmp_path, "valid", raw_match()))
    assert exclusion_reason(valid) is None


def test_build_end_to_end_sort_columns_and_gzip_csv(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    excluded = raw_match(date="2019-01-01")
    excluded["info"]["outcome"] = {"result": "no result"}

    numeric = raw_match(date="2020-03-01")
    numeric["info"]["teams"] = ["Bravo", "Alpha"]
    numeric["innings"][1] = make_innings(
        "Bravo",
        [delivery(), delivery(runs=2)],
        target={"runs": 2, "overs": 20},
    )

    other = raw_match(date="2020-03-01", teams=("Bravo", "Alpha"))
    other["innings"][1] = make_innings(
        "Alpha",
        [delivery(), delivery(runs=2)],
        target={"runs": 2, "overs": 20},
    )

    write_json(raw_dir, "z-last", other)
    write_json(raw_dir, "excluded", excluded)
    numeric_path = write_json(raw_dir, "335982", numeric)
    assert load_match(numeric_path)["match_id"] == "335982"

    out_path = tmp_path / "chases.csv.gz"
    result = build_dataset(raw_dir, out_path)

    assert isinstance(result, pd.DataFrame)
    assert result.columns.tolist() == EXPECTED_COLUMNS
    assert len(EXPECTED_COLUMNS) == 30
    expected_ids = ["335982", "335982", "z-last", "z-last"]
    assert result["match_id"].astype(str).tolist() == expected_ids
    assert "excluded" not in set(result["match_id"].astype(str))

    numeric_rows = result[result["match_id"].astype(str) == "335982"]
    assert set(numeric_rows["batting_team"]) == {"Bravo"}
    assert set(numeric_rows["bowling_team"]) == {"Alpha"}

    other_rows = result[result["match_id"].astype(str) == "z-last"]
    assert set(other_rows["batting_team"]) == {"Alpha"}
    assert set(other_rows["bowling_team"]) == {"Bravo"}

    assert out_path.read_bytes()[:2] == b"\x1f\x8b"
    from_csv = pd.read_csv(out_path, dtype={"match_id": str})
    assert from_csv.columns.tolist() == EXPECTED_COLUMNS
    assert from_csv["match_id"].tolist() == expected_ids
    assert len(from_csv) == len(result)
