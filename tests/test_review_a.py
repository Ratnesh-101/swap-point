import inspect
import itertools
import json
from collections import namedtuple

import numpy as np
import pandas as pd
import pytest

from swappoint import gate, points, policy, simulate
from swappoint.simulate import build
from tests.stubs import (
    StubModel,
    always_six_model,
    dot_or_one_model,
    make_ctx,
    make_point,
)

# ---------------------------------------------------------------------------
# Fix 1 (from worker test_fix1)
# ---------------------------------------------------------------------------

SQUAD_COLS = [
    "match_id",
    "team",
    "player",
    "sub_innings",
    "sub_over",
    "sub_ball",
    "out_innings",
    "out_over",
    "out_ball",
]


def test_load_squads_substitutions(tmp_path):
    data = {
        "info": {"teams": ["A", "B"], "players": {"A": ["P1", "P2", "P3"], "B": ["Q1", "Q2"]}},
        "innings": [
            {"team": "A", "overs": [
                {"over": 0, "deliveries": [{"replacements": {"match": [{"team": "A", "in": "P3", "out": "P1"}]}}]},
                {"over": 1, "deliveries": [
                    {"replacements": {"match": [{"team": "A", "in": "P3", "out": "P1"}]}},
                    {"replacements": {"match": [{"team": "A", "in": "P2", "out": "X9"}]}},
                ]},
            ]},
            {"team": "B", "overs": []},
            {"team": "A", "overs": [
                {"over": 0, "deliveries": [{"replacements": {"match": [{"team": "A", "in": "P1", "out": "P3"}]}}]}]},
            {"team": "B", "super_over": True, "overs": [
                {"over": 0, "deliveries": [{"replacements": {"match": [{"team": "B", "in": "Q2", "out": "Q1"}]}}]}]},
        ],
    }
    (tmp_path / "m1.json").write_text(json.dumps(data))
    df = points.load_squads(tmp_path)
    assert list(df.columns) == SQUAD_COLS
    assert set(df["match_id"]) == {"m1"}
    r = {t.player: t for t in df.itertuples()}
    assert set(r) == {"P1", "P2", "P3", "Q1", "Q2", "X9"}
    assert (r["P1"].out_innings, r["P1"].out_over, r["P1"].out_ball) == (1, 1, 1)
    assert pd.isna(r["P1"].sub_innings)
    assert (r["P3"].sub_innings, r["P3"].sub_over, r["P3"].sub_ball) == (1, 1, 1)
    assert pd.isna(r["P3"].out_innings)
    assert (r["P2"].sub_innings, r["P2"].sub_over, r["P2"].sub_ball) == (1, 2, 2)
    assert (r["X9"].out_innings, r["X9"].out_over, r["X9"].out_ball) == (1, 2, 2)
    assert pd.isna(r["X9"].sub_innings)
    assert pd.isna(r["Q1"].out_innings) and pd.isna(r["Q2"].sub_innings)
    assert r["P1"].team == "A" and r["Q1"].team == "B"


def test_sub_available_rules():
    Row = namedtuple("Row", "sub_innings sub_over sub_ball out_innings out_over out_ball",
                     defaults=[np.nan] * 3)
    assert not points._sub_available(Row(2, 5, 2, 1, 8, 3), 5)
    assert not points._sub_available(Row(1, 5, 2, 2, 4, 2), 5)
    assert not points._sub_available(Row(1, 5, 2, 2, 5, 1), 5)
    assert points._sub_available(Row(1, 5, 2, np.nan, np.nan, np.nan), 5)
    assert points._sub_available(Row(1, 5, 2, 2, 6, 1), 5)
    assert points._sub_available(Row(1, 5, 2, 2, 5, 2), 5)
    Short = namedtuple("Short", "sub_innings sub_over sub_ball")
    assert points._sub_available(Short(1, 5, 2), 5)


def test_context_excludes_players_who_left():
    df = pd.DataFrame([
        {"match_id": "M1", "season": 2020, "over": 3, "batting_team": "A",
         "striker": "P2", "non_striker": "P3", "runs_batter": 1, "wides": 0},
        {"match_id": "M1", "season": 2020, "over": 3, "batting_team": "A",
         "striker": "P2", "non_striker": "P3", "runs_batter": 0, "wides": 1},
    ])
    squads = pd.DataFrame([
        ("M1", "A", "P1", np.nan, np.nan, np.nan, 2, 3, 1),
        ("M1", "A", "P2", np.nan, np.nan, np.nan, np.nan, np.nan, np.nan),
        ("M1", "A", "P3", 1, 2, 1, np.nan, np.nan, np.nan),
    ], columns=SQUAD_COLS)
    row = {"match_id": "M1", "season": 2020, "over": 3, "runs_needed": 10, "balls_left": 12,
           "wkts": 2, "striker": "P2", "non_striker": "P3", "slow_slot": 0}
    ctx, _ = points.context(df, squads, StubModel(), row, [2020])
    playing = [ctx["players"][i] for i in ctx["order"]]
    assert "P1" not in playing


# ---------------------------------------------------------------------------
# Fix 2 (from worker test_fix2)
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _clear_cache():
    points._POSITION_MEANS_CACHE.clear()
    yield
    points._POSITION_MEANS_CACHE.clear()


def _data():
    teams = {"A": ("P1", "P2"), "B": ("P3", "P4")}
    balls = [
        {"match_id": mid, "season": season, "over": over, "batting_team": team,
         "striker": pair[0], "non_striker": pair[1], "runs_batter": 1, "wides": 0}
        for mid, season in (("M1", 2023), ("M2", 2024))
        for over in range(11, 20)
        for team, pair in teams.items()
    ]
    df = pd.DataFrame(balls)
    squads = pd.DataFrame(
        [{"match_id": mid, "team": team, "player": p,
          "sub_innings": 0, "sub_over": 0, "sub_ball": 0,
          "out_innings": 0, "out_over": 0, "out_ball": 0}
         for mid in ("M1", "M2") for team, pair in teams.items() for p in pair]
    )
    return df, squads


def _spy(monkeypatch):
    calls, real = [], points._position_means

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(points, "_position_means", spy)
    return calls


def test_side_and_context_call_position_means_once(monkeypatch):
    df, squads = _data()
    m = StubModel()
    calls = _spy(monkeypatch)

    for over in range(11, 20):
        points.side(df, squads, m, "M1", [2023, 2024])
        row = df[(df["match_id"] == "M1") & (df["over"] == over)].iloc[0]
        row = row.to_dict()
        row.update({"runs_needed": 20, "balls_left": (21 - over) * 6, "wkts": 2, "slow_slot": 0})
        points.context(df, squads, m, row, [2023, 2024])

    assert len(calls) == 1


def test_position_means_cache_key(monkeypatch):
    df, squads = _data()
    m = StubModel()
    calls = _spy(monkeypatch)

    points.side(df, squads, m, "M1", [2023, 2024])
    n = len(calls)

    points.side(df, squads, m, "M1", [2024, 2023])
    assert len(calls) == n

    points.side(df, squads, m, "M1", [2023])
    assert len(calls) == n + 1

    points.side(df, squads, m, "M2", [2023, 2024])
    assert len(calls) == n + 2

    points.side(df.copy(), squads, m, "M1", [2023, 2024])
    assert len(calls) == n + 3

    points.side(df.iloc[:-1], squads, m, "M1", [2023, 2024])
    assert len(calls) == n + 4


# ---------------------------------------------------------------------------
# Fix 3 (from worker test_fix3)
# ---------------------------------------------------------------------------

def _sub():
    return pd.DataFrame(
        {"match_id": ["A", "A", "A", "B", "C"], "p_model": [0.1, 0.4, 0.7, 0.9, 0.5], "won": [0, 1, 1, 0, 1]}
    )


def test_bootstrap_cal5_se_uses_full_match_weights(monkeypatch):
    sub = _sub()
    ids = sub["match_id"].to_numpy()
    p_all = sub["p_model"].to_numpy()
    won_all = sub["won"].to_numpy()
    w_full = np.asarray(gate.innings_weights(ids))

    real_cal = gate.calibration_error
    seen = []

    def spy(p, won, w, bins=5):
        seen.append((np.asarray(p, dtype=float), np.asarray(w, dtype=float)))
        return real_cal(p, won, w, bins=bins)

    monkeypatch.setattr(gate, "calibration_error", spy)
    se = gate._bootstrap_cal5_se(sub, n_boot=50)
    assert len(seen) == 50

    errs_ref, errs_buggy, any_diff = [], [], False
    for p, w in seen:
        rows = np.array([int(np.flatnonzero(p_all == v)[0]) for v in p])
        assert np.allclose(w, w_full[rows])
        w_buggy = np.asarray(gate.innings_weights(ids[rows]))
        any_diff |= not np.allclose(w_full[rows], w_buggy)
        errs_ref.append(real_cal(p_all[rows], won_all[rows], w_full[rows], bins=5))
        errs_buggy.append(real_cal(p_all[rows], won_all[rows], w_buggy, bins=5))

    assert any_diff
    assert np.isclose(se, np.std(errs_ref))
    assert not np.isclose(se, np.std(errs_buggy))


def test_gate_a_post2023_keys_and_none():
    rng = np.random.default_rng(7)
    n = 12
    df = pd.DataFrame(
        {
            "match_id": np.repeat(["M1", "M2", "M3", "M4"], 3),
            "season": np.repeat([2022, 2022, 2023, 2023], 3),
            "p_model": rng.uniform(0.05, 0.95, n),
            "p_base": rng.uniform(0.05, 0.95, n),
            "won": rng.integers(0, 2, n),
        }
    )
    post = gate.gate_a(df)["post2023"]
    assert set(post) == {"brier_model", "brier_base", "cal5", "cal10", "cal5_se"}
    assert "pass" not in post

    assert gate.gate_a(df.assign(season=2022))["post2023"] is None


# ---------------------------------------------------------------------------
# Fix 4 (from worker test_fix4)
# ---------------------------------------------------------------------------

P_SYN = 6
PROBS_SYN = [0.3, 0.2, 0.1, 0.05, 0.1, 0.05, 0.2]


def _meta(n=1, target=20):
    return [
        {
            "match_id": f"M{i}",
            "season": 2020,
            "target": target,
            "striker": "P0",
            "non_striker": "P1",
        }
        for i in range(n)
    ]


def _sides(meta):
    return {
        r["match_id"]: {
            "players": [f"P{j}" for j in range(P_SYN)],
            "batter_eff": np.zeros((P_SYN, 2)),
            "order": np.arange(P_SYN),
        }
        for r in meta
    }


def _is_int(v):
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


def test_synthesize_excludes_openers_from_order(monkeypatch):
    meta = _meta()
    side = _sides(meta)[meta[0]["match_id"]]
    s_idx = side["players"].index(meta[0]["striker"])
    ns_idx = side["players"].index(meta[0]["non_striker"])
    captured = []
    real_po = simulate._play_over

    def spy(m, ctx, point, state, u, match_eff, trace=None):
        captured.append(list(ctx["order"]))
        return real_po(m, ctx, point, state, u, match_eff, trace)

    monkeypatch.setattr(simulate, "_play_over", spy)
    simulate.synthesize(StubModel(probs=PROBS_SYN), meta, _sides(meta), seed=7)
    assert captured
    for order in captured:
        assert s_idx not in order
        assert ns_idx not in order


def test_synthesize_match_effect_once_per_match(monkeypatch):
    meta = _meta(2)
    calls = []

    class RecModel(StubModel):
        def match_effect(self, df):
            calls.append((len(df), list(df.columns)))
            return super().match_effect(df)

    model = RecModel(probs=PROBS_SYN, match_sd=(0.5, 0.5))
    captured = []
    real_po = simulate._play_over

    def spy(m, ctx, point, state, u, match_eff, trace=None):
        captured.append(tuple(np.asarray(match_eff, dtype=float).ravel().tolist()))
        return real_po(m, ctx, point, state, u, match_eff, trace)

    monkeypatch.setattr(simulate, "_play_over", spy)
    simulate.synthesize(model, meta, _sides(meta), seed=11)
    assert len(calls) == 2
    for n_rows, cols in calls:
        assert n_rows == 0
        assert cols == list(build.COLUMNS)
    blocks = [k for k, _ in itertools.groupby(captured)]
    assert len(blocks) == 2 and blocks[0] != blocks[1]


def test_synthesize_extras_ints_and_wicket_type():
    meta = _meta(2, target=120)
    df = simulate.synthesize(StubModel(probs=PROBS_SYN), meta, _sides(meta), 3)
    assert len(df) > 0
    for col in ("wides", "noballs", "byes", "legbyes", "penalty"):
        assert all(_is_int(v) for v in df[col])
    is_wkt = df["is_wicket"].astype(bool)
    assert is_wkt.any() and (~is_wkt).any()
    assert (df.loc[is_wkt, "wicket_type"] == "caught").all()
    assert (df.loc[~is_wkt, "wicket_type"] == "").all()


# ---------------------------------------------------------------------------
# Fix 5 (from worker test_fix5)
# ---------------------------------------------------------------------------

def test_play_over_always_six_balls_and_swap():
    m = always_six_model()
    ctx = make_ctx([f"p{i}" for i in range(5)])

    def run(n_balls, balls_left):
        point = make_point(balls_left=balls_left, runs_needed=50,
                           wkts=0, striker=0, non_striker=1)
        state = simulate.init_state(point, 2)
        return simulate.play_over(m, ctx, point, state,
                                  np.zeros((2, n_balls, 8)), np.zeros((2, 2)))

    st = run(2, 8)
    assert np.all(np.asarray(st["balls_left"]) == 6)
    assert np.all(np.asarray(st["striker"]) == 1)

    st = run(2, 6)
    assert np.all(np.asarray(st["balls_left"]) == 4)
    assert np.all(np.asarray(st["striker"]) == 0)

    st = run(8, 8)
    assert np.all(np.asarray(st["balls_left"]) == 0)
    assert np.all(np.asarray(st["striker"]) == 1)

    st = run(0, 8)
    assert np.all(np.asarray(st["balls_left"]) == 8)
    assert np.all(np.asarray(st["striker"]) == 0)


def test_fit_policy_and_values_p_swap_finite():
    m = dot_or_one_model()
    ctx = make_ctx([f"p{i}" for i in range(5)])
    items = [
        (ctx, make_point(balls_left=8, runs_needed=50, wkts=0, striker=0, non_striker=1)),
        (ctx, make_point(balls_left=7, runs_needed=50, wkts=0, striker=0, non_striker=1)),
    ]
    pol = policy.fit_policy(m, items, 0, 4)
    vals = policy.values(m, pol, ctx, items[0][1], 2, 0)
    p_swap = np.asarray(vals["p_swap"], dtype=float)
    assert p_swap.size > 0
    assert np.all(np.isfinite(p_swap))


# ---------------------------------------------------------------------------
# Fix 6 (from worker test_fix6)
# ---------------------------------------------------------------------------

def _items(n):
    return [
        (
            make_ctx([f"p{i}" for i in range(5)], order=[2, 3, 4]),
            make_point(match_id=f"m{j}", over=19, balls_left=12, runs_needed=20, wkts=2),
        )
        for j in range(n)
    ]


def test_fit_policy_max_items_default():
    assert inspect.signature(policy.fit_policy).parameters["max_items"].default == 1000


def test_fit_policy_max_items_selection(monkeypatch):
    real_init, seen = simulate.init_state, []

    def spy(*args, **kwargs):
        for v in tuple(args) + tuple(kwargs.values()):
            if isinstance(v, dict) and "match_id" in v:
                seen.append(v["match_id"])
        return real_init(*args, **kwargs)

    monkeypatch.setattr(simulate, "init_state", spy)
    m = always_six_model()

    def run(max_items, seed):
        seen.clear()
        policy.fit_policy(m, _items(12), seed, 4, max_items=max_items)
        return set(seen)

    sel = run(4, 7)
    assert len(sel) == 4 and run(4, 7) == sel
    assert run(4, 8) != sel
    s = run(4, (1, 2))
    assert run(4, (1, 2)) == s and run(4, (1, 3)) != s
    assert run(0, 7) == set()
    assert run(None, 7) == {f"m{j}" for j in range(12)}
    assert len(run(np.int64(3), 7)) == 3
