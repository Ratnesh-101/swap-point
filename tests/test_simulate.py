import copy
import time

import numpy as np
import pandas as pd
import pytest

from swappoint import build, simulate
from tests.stubs import (
    StubModel,
    always_six_model,
    dot_or_one_model,
    make_ctx,
    make_point,
    wicket_or_six_model,
)


PLAYERS = tuple(f"p{i}" for i in range(11))


def _ctx(**kwargs):
    return make_ctx(list(PLAYERS), **kwargs)


def _with_extras(model, **extras):
    current = dict(getattr(model, "extras", {}) or {})
    current.update(extras)
    model.extras = current
    return model


def _over_sizes(balls_left):
    remaining = int(balls_left)
    first = remaining % 6 or 6
    sizes = []
    while remaining:
        size = min(remaining, first if not sizes else 6)
        sizes.append(size)
        remaining -= size
    return sizes


def _run(model, ctx, point, n_sims, seed=12345, history=None):
    total_balls = int(point["balls_left"])
    state = simulate.init_state(point, n_sims)
    u = simulate.uniforms(seed, n_sims, total_balls)
    match_eff = simulate.match_draws(seed, ctx, n_sims)
    sizes = _over_sizes(total_balls)
    offset = 0

    for i, size in enumerate(sizes):
        current = dict(point)
        current["over"] = int(point["over"]) + i
        current["balls_left"] = sum(sizes[i:])
        state = simulate.play_over(
            model,
            ctx,
            current,
            state,
            u[:, offset : offset + size],
            match_eff,
        )
        offset += size
        if history is not None:
            history.append(copy.deepcopy(state))

        active = (
            (state["balls_left"] > 0)
            & (state["runs_needed"] > 0)
            & (state["wkts"] < 10)
        )
        if not active.any():
            break

    return state


def _win_mean(state):
    return float(np.mean(simulate.outcome(state) == 1.0))


@pytest.mark.parametrize(
    "runs_needed, extras, expected",
    [
        (36, None, 1.0),
        (37, None, 0.0),
        (
            37,
            {
                "p_illegal": [0] * 19 + [1.0],
                "illegal": [[1, 0, 0, 0]],
                "illegal_p": [1.0],
            },
            1.0,
        ),
    ],
)
def test_always_six_and_illegal_run(runs_needed, extras, expected):
    model = always_six_model()
    if extras is not None:
        model = _with_extras(model, **extras)
    point = make_point(
        over=19,
        runs_needed=runs_needed,
        balls_left=6,
        wkts=0,
    )
    state = _run(model, _ctx(), point, 8)
    assert _win_mean(state) == expected


def test_dot_or_one_win_probability():
    point = make_point(
        over=18,
        runs_needed=6,
        balls_left=12,
        wkts=0,
    )
    state = _run(
        dot_or_one_model(p_one=0.5),
        _ctx(),
        point,
        200_000,
        seed=202403,
    )
    assert _win_mean(state) == pytest.approx(0.6128, abs=0.005)


def test_wicket_or_six_last_pair():
    point = make_point(
        over=19,
        runs_needed=12,
        balls_left=2,
        wkts=9,
    )
    state = _run(
        wicket_or_six_model(p_wkt=0.2),
        _ctx(),
        point,
        200_000,
        seed=991,
    )
    assert _win_mean(state) == pytest.approx(0.64, abs=0.005)


def test_uniform_seeding():
    for seed, other in ((42, 43), ((7, 13), (13, 7))):
        a = simulate.uniforms(seed, 5, 9)
        b = simulate.uniforms(seed, 5, 9)
        c = simulate.uniforms(other, 5, 9)
        assert a.shape == (5, 9, 8)
        assert a.dtype == np.float32
        np.testing.assert_array_equal(a, b)
        assert not np.array_equal(a, c)


def test_match_draw_seeding_and_zero_sd():
    ctx = _ctx(match_mean=(0.4, -0.2), match_sd=(1.5, 0.75))
    for seed, other in ((42, 43), ((7, 13), (13, 7))):
        a = simulate.match_draws(seed, ctx, 12)
        b = simulate.match_draws(seed, ctx, 12)
        c = simulate.match_draws(other, ctx, 12)
        assert a.shape == (12, 2)
        np.testing.assert_array_equal(a, b)
        assert not np.array_equal(a, c)

    mean = (0.3, -0.7)
    draws = simulate.match_draws(42, _ctx(match_mean=mean), 12)
    np.testing.assert_allclose(draws, np.tile(mean, (12, 1)))


def test_outcome_values():
    state = {
        "runs_needed": np.array([-2, 0, 1, 2, 8, 1]),
        "wkts": np.array([0, 10, 0, 0, 10, 10]),
    }
    result = simulate.outcome(state)
    assert result.dtype == np.float64
    np.testing.assert_array_equal(
        result,
        np.array([1.0, 1.0, 0.5, 0.0, 0.0, 0.5]),
    )


def test_target_reached_mid_over_stops():
    point = make_point(
        over=19,
        runs_needed=6,
        balls_left=6,
        wkts=0,
    )
    state = _run(always_six_model(), _ctx(), point, 1)
    assert state["runs_needed"][0] <= 0
    assert state["balls_left"][0] == 5
    assert np.sum(state["p_balls"]) == 1
    np.testing.assert_array_equal(simulate.outcome(state), [1.0])


@pytest.mark.parametrize("balls_left, expected_left", [(6, 5), (1, 0)])
def test_all_out_stops_mid_over_and_on_last_ball(balls_left, expected_left):
    point = make_point(
        over=19,
        runs_needed=100,
        balls_left=balls_left,
        wkts=9,
    )
    state = _run(wicket_or_six_model(p_wkt=1.0), _ctx(), point, 1)
    assert state["wkts"][0] == 10
    assert state["balls_left"][0] == expected_left
    assert np.sum(state["p_balls"]) == 1
    np.testing.assert_array_equal(simulate.outcome(state), [0.0])


@pytest.mark.parametrize(
    "illegal, expected_faced",
    [
        ([[1, 0, 0, 0]], 0),
        ([[1, 0, 1, 0]], 1),
    ],
)
def test_wide_and_noball_balls_faced(illegal, expected_faced):
    model = _with_extras(
        dot_or_one_model(p_one=0.0),
        p_illegal=[0] * 19 + [1.0],
        illegal=illegal,
        illegal_p=[1.0],
    )
    point = make_point(
        over=19,
        runs_needed=1,
        balls_left=6,
        wkts=0,
        p_balls=np.zeros(len(PLAYERS), dtype=np.int64),
        p_runs=np.zeros(len(PLAYERS), dtype=np.int64),
    )
    state = _run(model, _ctx(), point, 1)
    assert np.sum(state["p_balls"]) == expected_faced
    np.testing.assert_array_equal(simulate.outcome(state), [1.0])


def test_more_than_three_illegal_deliveries_are_capped():
    model = _with_extras(
        dot_or_one_model(p_one=0.0),
        p_illegal=[0] * 19 + [1.0],
        illegal=[[1, 0, 0, 0]],
        illegal_p=[1.0],
    )
    point = make_point(
        over=19,
        runs_needed=100,
        balls_left=1,
        wkts=0,
    )
    state = _run(model, _ctx(), point, 1)
    assert state["runs_needed"][0] == 97


def test_eight_balls_play_two_then_six():
    point = make_point(
        over=18,
        runs_needed=10_000,
        balls_left=8,
        wkts=0,
    )
    history = []
    state = _run(
        dot_or_one_model(p_one=0.0),
        _ctx(),
        point,
        1,
        history=history,
    )
    assert len(history) == 2
    assert history[0]["balls_left"][0] == 6
    assert np.sum(history[0]["p_balls"]) == 2
    assert state["balls_left"][0] == 0
    assert np.sum(state["p_balls"]) == 8


def test_empty_order_ends_innings_on_wicket():
    point = make_point(
        over=19,
        runs_needed=100,
        balls_left=6,
        wkts=0,
    )
    state = _run(
        wicket_or_six_model(p_wkt=1.0),
        _ctx(order=[]),
        point,
        1,
    )
    assert state["wkts"][0] == 10
    np.testing.assert_array_equal(simulate.outcome(state), [0.0])


def test_odd_byes_rotate_strike():
    model = _with_extras(
        dot_or_one_model(p_one=0.0),
        dot_runs=[1],
        dot_p=[1.0],
    )
    point = make_point(
        over=19,
        runs_needed=20,
        balls_left=1,
        wkts=0,
        striker=0,
        non_striker=1,
    )
    state = _run(model, _ctx(), point, 1)
    assert state["runs_needed"][0] == 19
    assert state["striker"][0] == 1
    assert state["non_striker"][0] == 0


def test_swap_does_not_mutate_input_state():
    ctx = _ctx()
    state = simulate.init_state(make_point(balls_left=6), 2)
    before = copy.deepcopy(state)
    result = simulate.swap(state, ctx, np.array([True, False]), np.array([0, 0]))

    assert result is not state
    for key, value in before.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(state[key], value)
        else:
            assert state[key] == value


def test_synthesize_schema_wickets_and_pre_delivery_state():
    meta = [
        {
            "match_id": "m1",
            "date": pd.Timestamp("2022-05-01"),
            "season": 2022,
            "venue": "Test Ground",
            "batting_team": "A",
            "bowling_team": "B",
            "target": 48,
            "striker": 0,
            "non_striker": 1,
        }
    ]
    sides = {
        "m1": {
            "players": list(PLAYERS),
            "batter_eff": np.zeros((len(PLAYERS), 2)),
            "order": list(range(len(PLAYERS))),
        }
    }
    df = simulate.synthesize(always_six_model(), meta, sides, seed=17)

    assert list(df.columns) == list(build.COLUMNS)
    assert len(df) == 8
    assert not df["wicket_type"].isin(["retired out", "retired hurt"]).any()

    runs_needed = pd.to_numeric(df["runs_needed"]).to_numpy()
    balls_left = pd.to_numeric(df["legal_balls_left"]).to_numpy()
    np.testing.assert_allclose(
        runs_needed,
        runs_needed[0] - 6 * np.arange(len(df)),
    )
    np.testing.assert_allclose(
        balls_left,
        balls_left[0] - np.arange(len(df)),
    )
    assert df["wickets_lost"].nunique() == 1

    striker = df["striker"].iloc[0]
    non_striker = df["non_striker"].iloc[0]
    assert (df["striker"].iloc[:6] == striker).all()
    assert (df["non_striker"].iloc[:6] == non_striker).all()
    assert (df["striker"].iloc[6:] == non_striker).all()
    assert (df["non_striker"].iloc[6:] == striker).all()


def test_performance_twenty_thousand_sims_ten_overs():
    point = make_point(
        over=10,
        runs_needed=100_000,
        balls_left=60,
        wkts=0,
    )
    start = time.perf_counter()
    state = _run(
        dot_or_one_model(p_one=0.0),
        _ctx(),
        point,
        20_000,
        seed=202405,
    )
    elapsed = time.perf_counter() - start

    assert elapsed < 2.0
    assert np.all(state["balls_left"] == 0)