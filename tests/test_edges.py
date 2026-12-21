import json

import pytest

from swappoint.build import chase_rows
from swappoint.load import exclusion_reason, load_match


# --- Exclusions ---

_EXCL_STEM = "743981"
_EXCL_VENUE = "Test Oval"


def _excl_delivery(wide=False):
    delivery = {
        "batter": "Batter1",
        "bowler": "Bowler1",
        "non_striker": "Batter2",
        "runs": {"batter": 0, "extras": 0, "total": 0},
    }
    if wide:
        delivery["extras"] = {"wides": 1}
        delivery["runs"] = {"batter": 0, "extras": 1, "total": 1}
    return delivery


def _excl_inning(team, n_deliveries, target_overs=20, super_over=False, wides=0):
    innings = {"team": team}
    if target_overs is not None:
        innings["target"] = {"overs": target_overs}
    if super_over:
        innings["super_over"] = True
    overs = []
    for i in range(n_deliveries):
        over_index = i // 6
        if over_index == len(overs):
            overs.append({"over": over_index, "deliveries": []})
        overs[over_index]["deliveries"].append(_excl_delivery(wide=i < wides))
    innings["overs"] = overs
    return innings


def _excl_standard_innings():
    return [
        _excl_inning("Alpha", 3),
        _excl_inning("Beta", 2, wides=1),
    ]


def _excl_match(innings, outcome=None, dates=("2020-09-15",), season="2020/21"):
    return {
        "meta": {"data_version": "1.0.0", "created": "2024-01-01", "revision": 1},
        "info": {
            "city": "Test City",
            "venue": _EXCL_VENUE,
            "dates": list(dates),
            "season": season,
            "match_type": "T20",
            "teams": ["Alpha", "Beta"],
            "outcome": dict(outcome) if outcome is not None else {"result": "win"},
        },
        "innings": innings,
    }


def _excl_load(tmp_path, match, stem=_EXCL_STEM):
    path = tmp_path / f"{stem}.json"
    path.write_text(json.dumps(match), encoding="utf-8")
    return load_match(path)


def test_excl_no_result(tmp_path):
    loaded = _excl_load(tmp_path, _excl_match(_excl_standard_innings(), outcome={"result": "no result"}))
    reason = exclusion_reason(loaded)
    assert reason is not None
    assert isinstance(reason, str)


@pytest.mark.parametrize("with_super_over", [False, True], ids=["plain", "with_super_over"])
def test_excl_tie(tmp_path, with_super_over):
    innings = _excl_standard_innings()
    if with_super_over:
        innings.append(_excl_inning("Alpha", 1, super_over=True))
    loaded = _excl_load(tmp_path, _excl_match(innings, outcome={"result": "tie"}))
    reason = exclusion_reason(loaded)
    assert reason is not None
    assert isinstance(reason, str)


def test_excl_dl_method_even_with_full_target(tmp_path):
    loaded = _excl_load(
        tmp_path,
        _excl_match(_excl_standard_innings(), outcome={"result": "win", "method": "D/L"}),
    )
    reason = exclusion_reason(loaded)
    assert reason is not None
    assert isinstance(reason, str)


@pytest.mark.parametrize(
    "innings",
    [
        pytest.param([], id="zero_innings"),
        pytest.param(
            [_excl_inning("Alpha", 3), _excl_inning("Beta", 1, super_over=True)],
            id="one_normal_plus_one_super_over",
        ),
        pytest.param(
            [
                _excl_inning("Alpha", 1, super_over=True),
                _excl_inning("Beta", 1, super_over=True),
            ],
            id="two_super_over_only",
        ),
    ],
)
def test_excl_fewer_than_two_normal_innings(tmp_path, innings):
    loaded = _excl_load(tmp_path, _excl_match(innings))
    reason = exclusion_reason(loaded)
    assert reason is not None
    assert isinstance(reason, str)


@pytest.mark.parametrize(
    "second_target_overs",
    [18, 19.4, None],
    ids=["overs_18", "overs_19.4", "target_key_missing"],
)
def test_excl_second_innings_target_not_20(tmp_path, second_target_overs):
    innings = [
        _excl_inning("Alpha", 3),
        _excl_inning("Beta", 2, target_overs=second_target_overs),
    ]
    loaded = _excl_load(tmp_path, _excl_match(innings))
    reason = exclusion_reason(loaded)
    assert reason is not None
    assert isinstance(reason, str)


@pytest.mark.parametrize("position", ["end", "index_0"])
def test_excl_valid_match_super_over_ignored(tmp_path, position):
    super_over_innings = _excl_inning("Alpha", 1, super_over=True)
    innings = _excl_standard_innings()
    if position == "end":
        innings = innings + [super_over_innings]
    else:
        innings = [super_over_innings] + innings
    loaded = _excl_load(tmp_path, _excl_match(innings))
    assert exclusion_reason(loaded) is None
    rows = chase_rows(loaded)
    assert len(rows) == 2
    for row in rows:
        assert row["batting_team"] == "Beta"
        assert row["bowling_team"] == "Alpha"
        assert row["venue"] == _EXCL_VENUE


def test_excl_target_overs_boundaries(tmp_path):
    innings = [
        _excl_inning("Alpha", 3, target_overs=5),
        _excl_inning("Beta", 2, target_overs=20.0),
    ]
    loaded = _excl_load(tmp_path, _excl_match(innings))
    assert exclusion_reason(loaded) is None


@pytest.mark.parametrize(
    ("season_label", "dates", "expected_season"),
    [
        pytest.param("2007/08", ["2008-03-04"], 2008, id="label_2007_08_year_2008"),
        pytest.param("2020/21", ["2020-09-15"], 2020, id="label_2020_21_year_2020"),
        pytest.param(
            "2020/21",
            ["2020-12-31", "2021-01-01"],
            2020,
            id="two_dates_uses_first",
        ),
        pytest.param(2023, ["2024-01-05"], 2024, id="season_field_ignored"),
    ],
)
def test_excl_match_id_date_season(tmp_path, season_label, dates, expected_season):
    loaded = _excl_load(
        tmp_path,
        _excl_match(_excl_standard_innings(), dates=dates, season=season_label),
    )
    rows = chase_rows(loaded)
    assert len(rows) > 0
    for row in rows:
        assert isinstance(row["match_id"], str)
        assert row["match_id"] == _EXCL_STEM
        assert row["date"] == dates[0]
        assert row["season"] == expected_season


# --- Legality and Counts ---

def _leg_write_match(tmp_path, name, data):
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _leg_delivery(batter, non_striker, bowler, batter_runs=0, extras=None, runs_extra=None):
    extras = dict(extras) if extras else {}
    extras_total = sum(extras.values())
    runs = {"batter": batter_runs, "extras": extras_total, "total": batter_runs + extras_total}
    if runs_extra:
        runs.update(runs_extra)
    delivery = {
        "batter": batter,
        "non_striker": non_striker,
        "bowler": bowler,
        "runs": runs,
    }
    if extras:
        delivery["extras"] = extras
    return delivery


def _leg_match(overs, target_runs=20, target_overs=20):
    return {
        "info": {
            "season": "2007/08",
            "dates": ["2008-04-18"],
            "venue": "Test Ground",
            "teams": ["A", "B"],
            "outcome": {"winner": "A"},
            "overs": 20,
        },
        "innings": [
            {"team": "A", "overs": [], "super_over": False},
            {
                "team": "B",
                "target": {"runs": target_runs, "overs": target_overs},
                "overs": overs,
                "super_over": False,
            },
        ],
    }


def _leg_assert_second_innings(rows):
    assert rows
    assert all(r["batting_team"] == "B" for r in rows)
    assert all(r["bowling_team"] == "A" for r in rows)
    assert all(r["target"] == 20 for r in rows)


def test_legality_wides(tmp_path):
    overs = [
        {
            "over": 0,
            "deliveries": [
                _leg_delivery("B1", "B2", "P1", extras={"wides": 5}),
                _leg_delivery("B1", "B2", "P1", extras={"wides": 1}),
                _leg_delivery("B1", "B2", "P1"),
            ],
        }
    ]
    rows = chase_rows(load_match(_leg_write_match(tmp_path, "legality_wides.json", _leg_match(overs))))

    _leg_assert_second_innings(rows)
    assert len(rows) == 3
    assert rows[0]["match_id"] == "legality_wides"
    assert rows[0]["season"] == 2008
    assert rows[0]["venue"] == "Test Ground"
    assert all(r["over"] == 1 for r in rows)
    assert [r["ball_seq"] for r in rows] == [1, 2, 3]
    assert rows[0]["legal"] is False
    assert rows[1]["legal"] is False
    assert rows[2]["legal"] is True
    assert [r["wides"] for r in rows] == [5, 1, 0]
    for col in ("noballs", "byes", "legbyes", "penalty"):
        assert all(r[col] == 0 for r in rows)
    assert [r["runs_batter"] for r in rows] == [0, 0, 0]
    assert [r["runs_extras"] for r in rows] == [5, 1, 0]
    assert [r["runs_total"] for r in rows] == [5, 1, 0]
    assert [r["legal_balls_left"] for r in rows] == [120, 120, 120]
    assert [r["batter_balls"] for r in rows] == [0, 0, 0]
    assert [r["striker"] for r in rows] == ["B1", "B1", "B1"]
    assert [r["non_striker"] for r in rows] == ["B2", "B2", "B2"]
    assert [r["bowler"] for r in rows] == ["P1", "P1", "P1"]
    assert all(r["wickets_lost"] == 0 for r in rows)


def test_legality_no_balls(tmp_path):
    overs = [
        {
            "over": 0,
            "deliveries": [
                _leg_delivery("B1", "B2", "P1", batter_runs=4, extras={"noballs": 1}),
                _leg_delivery("B1", "B2", "P1", batter_runs=6, extras={"noballs": 1}),
                _leg_delivery("B1", "B2", "P1"),
            ],
        }
    ]
    rows = chase_rows(load_match(_leg_write_match(tmp_path, "legality_no_balls.json", _leg_match(overs))))

    _leg_assert_second_innings(rows)
    assert len(rows) == 3
    assert [r["ball_seq"] for r in rows] == [1, 2, 3]
    assert rows[0]["legal"] is False
    assert rows[1]["legal"] is False
    assert rows[2]["legal"] is True
    assert [r["noballs"] for r in rows] == [1, 1, 0]
    assert [r["wides"] for r in rows] == [0, 0, 0]
    assert [r["runs_batter"] for r in rows] == [4, 6, 0]
    assert [r["runs_extras"] for r in rows] == [1, 1, 0]
    assert [r["runs_total"] for r in rows] == [5, 7, 0]
    assert [r["batter_balls"] for r in rows] == [0, 1, 2]
    assert [r["legal_balls_left"] for r in rows] == [120, 120, 120]
    assert [r["runs_needed"] for r in rows] == [20, 15, 8]


def test_legality_simultaneous_extras(tmp_path):
    overs = [
        {
            "over": 0,
            "deliveries": [
                _leg_delivery("S1", "S2", "P1", extras={"noballs": 1, "legbyes": 2}),
                _leg_delivery("S2", "S1", "P1", batter_runs=2, extras={"noballs": 1, "byes": 1}),
                _leg_delivery("S1", "S2", "P1", extras={"wides": 1, "penalty": 5}),
            ],
        }
    ]
    rows = chase_rows(load_match(_leg_write_match(tmp_path, "legality_mixed_extras.json", _leg_match(overs))))

    _leg_assert_second_innings(rows)
    assert len(rows) == 3
    assert all(r["legal"] is False for r in rows)
    assert [r["ball_seq"] for r in rows] == [1, 2, 3]
    assert [r["striker"] for r in rows] == ["S1", "S2", "S1"]
    assert [r["non_striker"] for r in rows] == ["S2", "S1", "S2"]

    assert rows[0]["noballs"] == 1
    assert rows[0]["legbyes"] == 2
    assert rows[0]["wides"] == 0
    assert rows[0]["byes"] == 0
    assert rows[0]["penalty"] == 0
    assert rows[0]["runs_extras"] == 3
    assert rows[0]["runs_total"] == 3
    assert rows[0]["batter_runs"] == 0
    assert rows[0]["batter_balls"] == 0

    assert rows[1]["noballs"] == 1
    assert rows[1]["byes"] == 1
    assert rows[1]["wides"] == 0
    assert rows[1]["legbyes"] == 0
    assert rows[1]["penalty"] == 0
    assert rows[1]["runs_extras"] == 2
    assert rows[1]["runs_total"] == 4
    assert rows[1]["batter_runs"] == 0
    assert rows[1]["batter_balls"] == 0

    assert rows[2]["wides"] == 1
    assert rows[2]["penalty"] == 5
    assert rows[2]["noballs"] == 0
    assert rows[2]["byes"] == 0
    assert rows[2]["legbyes"] == 0
    assert rows[2]["runs_extras"] == 6
    assert rows[2]["runs_total"] == 6
    assert rows[2]["batter_runs"] == 0
    assert rows[2]["batter_balls"] == 1
    assert all(r["legal_balls_left"] == 120 for r in rows)


def test_legality_byes_legbyes_penalty_only(tmp_path):
    overs = [
        {
            "over": 0,
            "deliveries": [
                _leg_delivery("B1", "B2", "P1", extras={"byes": 2}),
                _leg_delivery("B1", "B2", "P1", extras={"legbyes": 1}),
                _leg_delivery("B1", "B2", "P1", extras={"penalty": 5}),
            ],
        }
    ]
    rows = chase_rows(load_match(_leg_write_match(tmp_path, "legality_byes_legbyes_penalty.json", _leg_match(overs))))

    _leg_assert_second_innings(rows)
    assert len(rows) == 3
    assert all(r["legal"] is True for r in rows)
    assert [r["runs_batter"] for r in rows] == [0, 0, 0]
    assert rows[0]["byes"] == 2
    assert rows[1]["legbyes"] == 1
    assert rows[2]["penalty"] == 5
    for row, zero_cols in (
        (rows[0], ("wides", "noballs", "legbyes", "penalty")),
        (rows[1], ("wides", "noballs", "byes", "penalty")),
        (rows[2], ("wides", "noballs", "byes", "legbyes")),
    ):
        for col in zero_cols:
            assert row[col] == 0
    assert [r["runs_extras"] for r in rows] == [2, 1, 5]
    assert [r["runs_total"] for r in rows] == [2, 1, 5]
    assert [r["batter_balls"] for r in rows] == [0, 1, 2]
    assert [r["legal_balls_left"] for r in rows] == [120, 119, 118]
    assert [r["runs_needed"] for r in rows] == [20, 18, 17]


def test_legality_extras_defaults_missing_partial_and_zero(tmp_path):
    overs = [
        {
            "over": 0,
            "deliveries": [
                _leg_delivery("B1", "B2", "P1"),
                _leg_delivery("B1", "B2", "P1", extras={"byes": 1}),
                _leg_delivery("B1", "B2", "P1", extras={"wides": 0, "noballs": 0}),
            ],
        }
    ]
    rows = chase_rows(load_match(_leg_write_match(tmp_path, "legality_extras_defaults.json", _leg_match(overs))))

    _leg_assert_second_innings(rows)
    assert len(rows) == 3
    assert all(r["legal"] is True for r in rows)
    for col in ("wides", "noballs", "byes", "legbyes", "penalty"):
        assert rows[0][col] == 0
        assert rows[2][col] == 0
    assert rows[1]["byes"] == 1
    for col in ("wides", "noballs", "legbyes", "penalty"):
        assert rows[1][col] == 0
    assert rows[2]["legal"] is True
    assert [r["batter_balls"] for r in rows] == [0, 1, 2]
    assert [r["legal_balls_left"] for r in rows] == [120, 119, 118]
    assert [r["runs_extras"] for r in rows] == [0, 1, 0]
    assert [r["runs_total"] for r in rows] == [0, 1, 0]


def test_legality_over_numbering_and_ball_seq_reset(tmp_path):
    over_four = [
        _leg_delivery("B1", "B2", "P1", extras={"wides": 1}),
        _leg_delivery("B1", "B2", "P1", extras={"wides": 1}),
        _leg_delivery("B1", "B2", "P1", extras={"noballs": 1}),
    ] + [_leg_delivery("B1", "B2", "P1") for _ in range(6)]
    over_five = [_leg_delivery("B1", "B2", "P1")]
    overs = [
        {"over": 4, "deliveries": over_four},
        {"over": 5, "deliveries": over_five},
    ]
    rows = chase_rows(load_match(_leg_write_match(tmp_path, "legality_over_seq.json", _leg_match(overs))))

    _leg_assert_second_innings(rows)
    assert len(rows) == 10
    assert [r["over"] for r in rows] == [5] * 9 + [6]
    assert [r["ball_seq"] for r in rows] == list(range(1, 10)) + [1]
    expected_legal = [False, False, False] + [True] * 7
    for row, expected in zip(rows, expected_legal):
        assert row["legal"] is expected
    assert [r["wides"] for r in rows] == [1, 1] + [0] * 8
    assert [r["noballs"] for r in rows] == [0, 0, 1] + [0] * 7


def test_legality_non_boundary_batter_runs(tmp_path):
    overs = [
        {
            "over": 0,
            "deliveries": [
                _leg_delivery("B1", "B2", "P1", batter_runs=4, runs_extra={"non_boundary": True}),
                _leg_delivery("B1", "B2", "P1", batter_runs=6, runs_extra={"non_boundary": True}),
            ],
        }
    ]
    rows = chase_rows(load_match(_leg_write_match(tmp_path, "legality_non_boundary.json", _leg_match(overs))))

    _leg_assert_second_innings(rows)
    assert len(rows) == 2
    assert [r["over"] for r in rows] == [1, 1]
    assert [r["ball_seq"] for r in rows] == [1, 2]
    assert [r["runs_batter"] for r in rows] == [4, 6]
    assert [r["runs_extras"] for r in rows] == [0, 0]
    assert [r["runs_total"] for r in rows] == [4, 6]
    assert rows[0]["legal"] is True
    assert rows[1]["legal"] is True
    assert [r["batter_balls"] for r in rows] == [0, 1]
    assert [r["legal_balls_left"] for r in rows] == [120, 119]


# --- Next Batter and State Before Delivery ---

def _nb_wicket(kind, player_out):
    return {"kind": kind, "player_out": player_out}


def _nb_delivery(over, striker, non_striker, bowler, batter_runs=0, extras=None, wickets=None):
    extras = dict(extras or {})
    extras_total = sum(extras.values())
    delivery = {
        "over": over - 1,
        "batter": striker,
        "non_striker": non_striker,
        "bowler": bowler,
        "runs": {"batter": batter_runs, "extras": extras_total, "total": batter_runs + extras_total},
        "extras": extras,
    }
    if wickets:
        delivery["wickets"] = wickets
    return delivery


def _nb_write_match(tmp_path, second, first=None, target_runs=100, target_overs=20, stem="state_case"):
    if first is None:
        first = [
            _nb_delivery(1, "P", "Q", "R", batter_runs=1),
            _nb_delivery(1, "Q", "P", "R"),
        ]

    def _overs(deliveries):
        grouped = {}
        for delivery in deliveries:
            grouped.setdefault(delivery["over"], []).append(delivery)
        return [{"over": over, "deliveries": grouped[over]} for over in sorted(grouped)]

    match = {
        "info": {
            "season": 2024,
            "dates": ["2024-04-12"],
            "venue": "Test Ground",
            "teams": ["PUNE", "MUM"],
            "outcome": {"winner": "MUM"},
            "overs": 20,
        },
        "innings": [
            {"team": "PUNE", "overs": _overs(first), "super_over": False},
            {
                "team": "MUM",
                "target": {"runs": target_runs, "overs": target_overs},
                "overs": _overs(second),
                "super_over": False,
            },
        ],
    }
    path = tmp_path / f"{stem}.json"
    path.write_text(json.dumps(match), encoding="utf-8")
    return chase_rows(load_match(path))


def test_state_next_batter_penultimate_wicket_and_final_delivery(tmp_path):
    second = [
        _nb_delivery(1, "A", "B", "X", wickets=[_nb_wicket("run out", "B")]),
        _nb_delivery(1, "A", "W3", "X", wickets=[_nb_wicket("bowled", "A")]),
        _nb_delivery(1, "W4", "W3", "X", wickets=[_nb_wicket("bowled", "W4")]),
        _nb_delivery(1, "W5", "W3", "X", wickets=[_nb_wicket("bowled", "W5")]),
        _nb_delivery(1, "W6", "W3", "X", wickets=[_nb_wicket("bowled", "W6")]),
        _nb_delivery(1, "W7", "W3", "X", wickets=[_nb_wicket("bowled", "W7")]),
        _nb_delivery(2, "W8", "W3", "X", wickets=[_nb_wicket("bowled", "W8")]),
        _nb_delivery(2, "W9", "W3", "X", wickets=[_nb_wicket("bowled", "W9")]),
        _nb_delivery(2, "W10", "W3", "X"),
        _nb_delivery(2, "W10", "W3", "X"),
        _nb_delivery(2, "W10", "W3", "X", wickets=[_nb_wicket("bowled", "W10")]),
        _nb_delivery(2, "C", "W3", "X"),
    ]
    rows = _nb_write_match(tmp_path, second, target_runs=50)
    assert [r["next_batter"] for r in rows] == [
        "W3", "W4", "W5", "W6", "W7", "W8", "W9", "W10", "C", "C", "C", "",
    ]
    assert rows[10]["is_wicket"] is True
    assert rows[10]["wicket_type"] == "bowled"
    assert rows[10]["player_out"] == "W10"
    assert rows[10]["wickets_lost"] == 8
    assert rows[11]["is_wicket"] is False
    assert rows[11]["wickets_lost"] == 9
    assert rows[11]["striker"] == "C"
    assert rows[11]["non_striker"] == "W3"


def test_state_next_batter_retired_hurt_return(tmp_path):
    second = [
        _nb_delivery(1, "A", "B", "X", batter_runs=1),
        _nb_delivery(1, "B", "A", "X", wickets=[_nb_wicket("retired hurt", "A")]),
        _nb_delivery(1, "B", "C", "X", wickets=[_nb_wicket("caught", "B")]),
        _nb_delivery(1, "D", "C", "X", wickets=[_nb_wicket("bowled", "D")]),
        _nb_delivery(1, "A", "C", "X"),
    ]
    rows = _nb_write_match(tmp_path, second, target_runs=40)
    assert [r["next_batter"] for r in rows] == ["C", "C", "D", "", ""]
    assert all(r["next_batter"] != "A" for r in rows)
    assert rows[1]["is_wicket"] is False
    assert rows[1]["wicket_type"] == "retired hurt"
    assert rows[2]["wickets_lost"] == 0
    assert rows[3]["wickets_lost"] == 1
    assert rows[4]["striker"] == "A"
    assert rows[4]["batter_runs"] == 1
    assert rows[4]["batter_balls"] == 1
    assert rows[4]["wickets_lost"] == 2


def test_state_next_batter_first_appearance_non_striker_final_and_wide(tmp_path):
    first_with_c = [
        _nb_delivery(1, "P", "C", "Q"),
        _nb_delivery(1, "C", "P", "Q"),
    ]
    second_a = [
        _nb_delivery(1, "A", "B", "X", wickets=[_nb_wicket("run out", "B")]),
        _nb_delivery(1, "A", "C", "X"),
    ]
    rows = _nb_write_match(
        tmp_path, second_a, first=first_with_c, target_runs=20, stem="state_ns_final"
    )
    assert [r["next_batter"] for r in rows] == ["C", ""]
    assert rows[0]["non_striker"] == "B"
    assert rows[1]["non_striker"] == "C"

    second_b = [
        _nb_delivery(1, "A", "B", "X", wickets=[_nb_wicket("run out", "B")]),
        _nb_delivery(1, "A", "C", "X", extras={"wides": 1}),
    ]
    rows = _nb_write_match(
        tmp_path, second_b, first=first_with_c, target_runs=20, stem="state_wide"
    )
    assert [r["next_batter"] for r in rows] == ["C", ""]
    assert rows[1]["legal"] is False
    assert rows[1]["wides"] == 1


def test_state_next_batter_innings_ends_on_wicket(tmp_path):
    second = [
        _nb_delivery(1, "A", "B", "X"),
        _nb_delivery(1, "A", "B", "X", wickets=[_nb_wicket("bowled", "A")]),
    ]
    rows = _nb_write_match(tmp_path, second, target_runs=30)
    assert len(rows) == 2
    assert [r["next_batter"] for r in rows] == ["", ""]
    assert rows[1]["is_wicket"] is True
    assert rows[1]["wicket_type"] == "bowled"
    assert rows[1]["player_out"] == "A"


def test_state_initial_state_first_delivery(tmp_path):
    second = [_nb_delivery(1, "A", "B", "X", batter_runs=2)]
    rows = _nb_write_match(tmp_path, second, target_runs=143, target_overs=20, stem="state_initial")
    assert len(rows) == 1
    assert rows[0]["match_id"] == "state_initial"
    assert rows[0]["runs_needed"] == 143
    assert rows[0]["legal_balls_left"] == 120
    assert rows[0]["wickets_lost"] == 0
    assert rows[0]["batter_runs"] == 0
    assert rows[0]["batter_balls"] == 0


def test_state_before_boundary_and_wicket(tmp_path):
    second = [
        _nb_delivery(1, "A", "B", "X"),
        _nb_delivery(1, "A", "B", "X", batter_runs=2),
        _nb_delivery(1, "A", "B", "X", batter_runs=4),
        _nb_delivery(1, "A", "B", "X"),
        _nb_delivery(1, "A", "B", "X", batter_runs=4),
        _nb_delivery(1, "A", "B", "X", batter_runs=6),
        _nb_delivery(2, "A", "B", "X"),
        _nb_delivery(2, "A", "B", "X", wickets=[_nb_wicket("caught", "A")]),
    ]
    rows = _nb_write_match(tmp_path, second, target_runs=60)
    assert rows[5]["striker"] == "A"
    assert rows[5]["runs_batter"] == 6
    assert rows[5]["batter_runs"] == 10
    assert rows[5]["batter_balls"] == 5
    assert rows[6]["striker"] == "A"
    assert rows[6]["batter_runs"] == 16
    assert rows[6]["batter_balls"] == 6
    assert rows[7]["batter_runs"] == 16
    assert rows[7]["batter_balls"] == 7
    assert rows[7]["is_wicket"] is True


def test_state_legal_balls_left_clamp_seven_ball_over(tmp_path):
    second = []
    for over in range(1, 7):
        for _ball in range(7):
            second.append(_nb_delivery(over, "A", "B", "X"))
    for over in range(7, 19):
        for _ball in range(6):
            second.append(_nb_delivery(over, "A", "B", "X"))
    for _ball in range(7):
        second.append(_nb_delivery(19, "A", "B", "X"))
    second.append(_nb_delivery(19, "A", "B", "X", extras={"wides": 1}))
    rows = _nb_write_match(tmp_path, second, target_runs=200, target_overs=20)
    assert len(rows) == 122
    assert [r["legal_balls_left"] for r in rows[114:]] == [6, 5, 4, 3, 2, 1, 1, 1]
    assert rows[120]["over"] == 19
    assert rows[120]["ball_seq"] == 7
    assert rows[120]["legal"] is True
    assert rows[120]["legal_balls_left"] == 1
    assert rows[121]["legal"] is False
    assert rows[121]["wides"] == 1
    assert rows[121]["ball_seq"] == 8
    assert rows[121]["legal_balls_left"] == 1
    assert all(r["legal_balls_left"] >= 1 for r in rows)


def test_state_legal_balls_left_short_over_decrements_by_five(tmp_path):
    second = []
    for over in range(1, 19):
        for _ball in range(6):
            second.append(_nb_delivery(over, "A", "B", "X"))
    for _ball in range(5):
        second.append(_nb_delivery(19, "A", "B", "X"))
    for _ball in range(6):
        second.append(_nb_delivery(20, "A", "B", "X"))
    rows = _nb_write_match(tmp_path, second, target_runs=180, target_overs=20)
    assert len(rows) == 119
    assert rows[102]["legal_balls_left"] == 18
    assert rows[108]["legal_balls_left"] == 12
    assert rows[112]["legal_balls_left"] == 8
    assert rows[113]["legal_balls_left"] == 7
    assert rows[108]["over"] == 19 and rows[108]["ball_seq"] == 1
    assert rows[112]["over"] == 19 and rows[112]["ball_seq"] == 5
    assert rows[113]["over"] == 20 and rows[113]["ball_seq"] == 1
    assert rows[108]["legal_balls_left"] - rows[113]["legal_balls_left"] == 5


def test_state_persists_across_wicket_and_over_change(tmp_path):
    second = [
        _nb_delivery(1, "A", "B", "X", batter_runs=2),
        _nb_delivery(1, "A", "B", "X", batter_runs=2),
        _nb_delivery(1, "A", "B", "X", wickets=[_nb_wicket("run out", "B")]),
        _nb_delivery(1, "A", "C", "X", batter_runs=1),
        _nb_delivery(1, "C", "A", "X"),
        _nb_delivery(1, "C", "A", "X", batter_runs=1),
        _nb_delivery(2, "A", "C", "X", batter_runs=4),
    ]
    rows = _nb_write_match(tmp_path, second, target_runs=70)
    assert len(rows) == 7
    assert [(r["over"], r["ball_seq"], r["striker"]) for r in rows] == [
        (1, 1, "A"), (1, 2, "A"), (1, 3, "A"), (1, 4, "A"),
        (1, 5, "C"), (1, 6, "C"), (2, 1, "A"),
    ]
    assert rows[2]["batter_runs"] == 4
    assert rows[2]["batter_balls"] == 2
    assert rows[2]["wickets_lost"] == 0
    assert rows[2]["is_wicket"] is True
    assert rows[2]["wicket_type"] == "run out"
    assert rows[2]["player_out"] == "B"
    assert rows[3]["batter_runs"] == 4
    assert rows[3]["batter_balls"] == 3
    assert rows[3]["wickets_lost"] == 1
    assert rows[4]["striker"] == "C"
    assert rows[4]["batter_runs"] == 0
    assert rows[4]["batter_balls"] == 0
    assert rows[6]["striker"] == "A"
    assert rows[6]["batter_runs"] == 5
    assert rows[6]["batter_balls"] == 4
    assert rows[6]["wickets_lost"] == 1


# --- Retirements ---

def _ret_write_match(tmp_path, innings):
    match = {
        "info": {
            "season": 2024,
            "dates": ["2024-06-01"],
            "venue": "Test Ground",
            "teams": ["Defending XI", "Chasing XI"],
            "outcome": {"winner": "Chasing XI"},
            "overs": 20,
        },
        "innings": [
            {"team": "Defending XI", "overs": [], "super_over": False},
            innings,
        ],
    }
    path = tmp_path / "match.json"
    path.write_text(json.dumps(match), encoding="utf-8")
    return load_match(path)


def _ret_innings(overs_deliveries):
    return {
        "team": "Chasing XI",
        "target": {"runs": 100, "overs": 20.0},
        "overs": [
            {"over": i, "deliveries": deliveries}
            for i, deliveries in enumerate(overs_deliveries)
        ],
        "super_over": False,
    }


def _ret_d(batter, non_striker, batter_runs=0, extras_runs=0, extras_types=None,
           wickets=None, bowler="B. Bowler"):
    delivery = {
        "batter": batter,
        "non_striker": non_striker,
        "bowler": bowler,
        "runs": {
            "batter": batter_runs,
            "extras": extras_runs,
            "total": batter_runs + extras_runs,
        },
    }
    if extras_types is not None:
        delivery["extras"] = extras_types
    if wickets is not None:
        delivery["wickets"] = wickets
    return delivery


def test_retire_hurt_striker_is_not_wicket_and_wickets_lost_unchanged(tmp_path):
    deliveries = [
        _ret_d("A1", "A2", batter_runs=4,
               wickets=[{"kind": "retired hurt", "player_out": "A1"}]),
        _ret_d("A3", "A2"),
        _ret_d("A3", "A2"),
    ]
    rows = chase_rows(_ret_write_match(tmp_path, _ret_innings([deliveries])))
    assert len(rows) == 3
    assert rows[0]["wicket_type"] == "retired hurt"
    assert rows[0]["player_out"] == "A1"
    assert rows[0]["is_wicket"] is False
    assert rows[0]["wickets_lost"] == 0
    assert rows[1]["wickets_lost"] == 0
    assert rows[2]["wickets_lost"] == 0


def test_retire_hurt_non_striker_player_out_is_not_striker(tmp_path):
    deliveries = [
        _ret_d("B1", "B2", batter_runs=1,
               wickets=[{"kind": "retired hurt", "player_out": "B2"}]),
        _ret_d("B1", "B3"),
    ]
    rows = chase_rows(_ret_write_match(tmp_path, _ret_innings([deliveries])))
    assert len(rows) == 2
    assert rows[0]["wicket_type"] == "retired hurt"
    assert rows[0]["player_out"] == "B2"
    assert rows[0]["player_out"] != "B1"
    assert rows[0]["is_wicket"] is False
    assert rows[0]["wickets_lost"] == 0
    assert rows[1]["wickets_lost"] == 0


def test_retire_hurt_batter_returns_keeping_runs_and_balls(tmp_path):
    over0 = [
        _ret_d("C1", "C2", batter_runs=2),
        _ret_d("C1", "C2", batter_runs=4,
               wickets=[{"kind": "retired hurt", "player_out": "C1"}]),
        _ret_d("C3", "C2"),
    ]
    over1 = [
        _ret_d("C3", "C2", wickets=[{"kind": "bowled", "player_out": "C3"}]),
        _ret_d("C1", "C2"),
    ]
    rows = chase_rows(_ret_write_match(tmp_path, _ret_innings([over0, over1])))
    assert len(rows) == 5
    assert rows[0]["batter_runs"] == 0
    assert rows[0]["batter_balls"] == 0
    assert rows[1]["batter_runs"] == 2
    assert rows[1]["batter_balls"] == 1
    assert rows[1]["is_wicket"] is False
    assert rows[1]["next_batter"] == "C3"
    assert rows[2]["wickets_lost"] == 0
    assert rows[3]["is_wicket"] is True
    assert rows[3]["wicket_type"] == "bowled"
    assert rows[3]["player_out"] == "C3"
    assert rows[3]["next_batter"] == ""
    assert rows[4]["batter_runs"] == 6
    assert rows[4]["batter_balls"] == 2
    assert rows[4]["wickets_lost"] == 1


def test_retire_out_is_wicket_and_wickets_lost_increases_next_delivery(tmp_path):
    deliveries = [
        _ret_d("E1", "E2", wickets=[{"kind": "retired out", "player_out": "E1"}]),
        _ret_d("E3", "E2", wickets=[{"kind": "retired out", "player_out": "E2"}]),
        _ret_d("E3", "E4"),
    ]
    rows = chase_rows(_ret_write_match(tmp_path, _ret_innings([deliveries])))
    assert len(rows) == 3
    assert rows[0]["is_wicket"] is True
    assert rows[0]["wicket_type"] == "retired out"
    assert rows[0]["player_out"] == "E1"
    assert rows[0]["wickets_lost"] == 0
    assert rows[1]["wickets_lost"] == 1
    assert rows[1]["is_wicket"] is True
    assert rows[1]["wicket_type"] == "retired out"
    assert rows[1]["player_out"] == "E2"
    assert rows[2]["wickets_lost"] == 2


def test_retire_run_out_non_striker_striker_stats_untouched(tmp_path):
    deliveries = [
        _ret_d("F1", "F2", batter_runs=1,
               wickets=[{"kind": "run out", "player_out": "F2"}]),
        _ret_d("F1", "F3", batter_runs=2),
        _ret_d("F1", "F3", batter_runs=4),
    ]
    rows = chase_rows(_ret_write_match(tmp_path, _ret_innings([deliveries])))
    assert len(rows) == 3
    assert rows[0]["is_wicket"] is True
    assert rows[0]["wicket_type"] == "run out"
    assert rows[0]["player_out"] == "F2"
    assert rows[0]["wickets_lost"] == 0
    assert rows[1]["wickets_lost"] == 1
    assert rows[1]["batter_runs"] == 1
    assert rows[1]["batter_balls"] == 1
    assert rows[2]["batter_runs"] == 3
    assert rows[2]["batter_balls"] == 2


def test_retire_stumped_off_wide_and_run_out_off_no_ball_not_legal(tmp_path):
    deliveries = [
        _ret_d("G1", "G2", extras_runs=1, extras_types={"wides": 1},
               wickets=[{"kind": "stumped", "player_out": "G1"}]),
        _ret_d("G3", "G2"),
        _ret_d("G3", "G2", extras_runs=1, extras_types={"noballs": 1},
               wickets=[{"kind": "run out", "player_out": "G2"}]),
        _ret_d("G4", "G3"),
    ]
    rows = chase_rows(_ret_write_match(tmp_path, _ret_innings([deliveries])))
    assert len(rows) == 4
    assert rows[0]["is_wicket"] is True
    assert rows[0]["wicket_type"] == "stumped"
    assert rows[0]["player_out"] == "G1"
    assert rows[1]["wickets_lost"] == 1
    assert rows[1]["legal_balls_left"] == rows[0]["legal_balls_left"]
    assert rows[2]["is_wicket"] is True
    assert rows[2]["wicket_type"] == "run out"
    assert rows[2]["player_out"] == "G2"
    assert rows[3]["wickets_lost"] == 2
    assert rows[3]["legal_balls_left"] == rows[2]["legal_balls_left"]


def test_retire_missing_wickets_key_same_as_empty_list(tmp_path):
    deliveries = [
        _ret_d("I1", "I2"),
        _ret_d("I1", "I2", wickets=[]),
    ]
    rows = chase_rows(_ret_write_match(tmp_path, _ret_innings([deliveries])))
    assert len(rows) == 2
    for row in rows:
        assert row["wicket_type"] == ""
        assert row["player_out"] == ""
        assert row["is_wicket"] is False


def test_retire_obstructing_the_field_and_wicket_on_final_delivery(tmp_path):
    deliveries = [
        _ret_d("H1", "H2",
               wickets=[{"kind": "obstructing the field", "player_out": "H1"}]),
        _ret_d("H3", "H2", wickets=[{"kind": "bowled", "player_out": "H3"}]),
    ]
    rows = chase_rows(_ret_write_match(tmp_path, _ret_innings([deliveries])))
    assert len(rows) == 2
    assert rows[0]["is_wicket"] is True
    assert rows[0]["wicket_type"] == "obstructing the field"
    assert rows[0]["player_out"] == "H1"
    assert rows[0]["wickets_lost"] == 0
    assert rows[0]["next_batter"] == "H3"
    assert rows[1]["is_wicket"] is True
    assert rows[1]["wicket_type"] == "bowled"
    assert rows[1]["player_out"] == "H3"
    assert rows[1]["wickets_lost"] == 1
    assert rows[1]["next_batter"] == ""
