"""Tests for swappoint.price."""

import functools

import numpy as np
import pandas as pd
import pytest

from swappoint.price import (
    bootstrap,
    evaluate,
    fit,
    fit_checked,
    monotone_ok,
    predict,
    price,
    training_rows,
)

MODEL_KEYS = ("z0", "r0", "s0", "s1")

RAW_COLUMNS = [
    "match_id",
    "season",
    "over",
    "ball",
    "runs_needed",
    "wickets_lost",
    "runs_total",
    "legal_balls_left",
]


def _expit(x):
    x = np.clip(np.asarray(x, dtype=float), -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-x))


def _as_float(value):
    return float(np.asarray(value, dtype=float).reshape(-1)[0])


def _rows_frame(u, b, w, won, match_id=None):
    u = np.asarray(u, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    w = np.asarray(w, dtype=int).ravel()
    won = np.asarray(won, dtype=int).ravel()
    if match_id is None:
        match_id = np.arange(1, u.size + 1)
    return pd.DataFrame(
        {
            "match_id": np.asarray(match_id).ravel(),
            "runs_needed": u,
            "legal_balls_left": b,
            "wickets_lost": w,
            "won": won,
        }
    )


def _rule_labels(u, b, w, rng):
    p = np.clip(_expit((b - u) / 12.0 - 0.35 * w), 0.03, 0.97)
    return (rng.random(np.size(u)) < p).astype(int)


def _flat_model():
    return {"z0": np.full(10, 50.0), "r0": 1.0, "s0": 10.0, "s1": 0.0}


def _delivery(match_id, season, over, ball, runs_needed, wickets_lost, runs_total):
    return {
        "match_id": match_id,
        "season": season,
        "over": over,
        "ball": ball,
        "runs_needed": runs_needed,
        "wickets_lost": wickets_lost,
        "runs_total": runs_total,
        "legal_balls_left": max(120 - (over * 6 + ball - 1), 0),
    }


def _raw(deliveries):
    return pd.DataFrame(deliveries, columns=RAW_COLUMNS)


def _wicket_fn(step, k=0.5):
    # Z(u, w) = u + step * w, so the exact price is ceil(Z(u, w) - Z(u, w-1)).
    def fn(u, b, w):
        u = np.asarray(u, dtype=float)
        z = (np.asarray(b, dtype=float) - u - step * np.asarray(w, dtype=float)) / k
        return np.where(u <= 0, 1.0, _expit(z))

    return fn


def _step_fn(u, b, w):
    return np.where(np.asarray(u, dtype=float) <= 5, 1.0, 0.0)


def _const_fn(value):
    def fn(u, b, w):
        return value + 0.0 * np.asarray(u, dtype=float)

    return fn


def _brute_price(fn, runs_needed, balls_left, wickets_lost, max_extra=200):
    base = _as_float(fn(runs_needed, balls_left, wickets_lost))
    for extra in range(max_extra + 1):
        if _as_float(fn(runs_needed - extra, balls_left, wickets_lost + 1)) >= base:
            return float(extra)
    return float("nan")


def _params_close(m1, m2):
    if not np.allclose(
        np.asarray(m1["z0"], dtype=float),
        np.asarray(m2["z0"], dtype=float),
        rtol=1e-4,
        atol=1e-6,
    ):
        return False
    return all(
        _as_float(m1[k]) == pytest.approx(_as_float(m2[k]), rel=1e-4, abs=1e-6)
        for k in ("r0", "s0", "s1")
    )


@pytest.fixture(scope="session")
def sim():
    rng = np.random.default_rng(12345)
    truth = {
        "z0": np.linspace(25.0, 205.0, 10).tolist(),
        "r0": 2.2,
        "s0": 12.0,
        "s1": 0.0,
    }

    n = 5000
    u = rng.integers(1, 220, size=n).astype(float)
    b = rng.integers(1, 121, size=n).astype(float)
    w = rng.integers(0, 10, size=n)

    p_true = np.asarray(predict(truth, u, b, w), dtype=float)
    won = (rng.random(n) < p_true).astype(int)
    rows = _rows_frame(u, b, w, won)
    return {"u": u, "b": b, "w": w, "truth": truth, "rows": rows, "p_true": p_true}


def test_training_rows_selects_first_delivery_in_window():
    df = _raw(
        [
            _delivery(1, 2019, 3, 2, 82, 1, 95),
            _delivery(1, 2019, 7, 1, 70, 1, 95),
            _delivery(1, 2019, 12, 3, 55, 2, 95),
            _delivery(2, 2019, 2, 1, 100, 0, 60),
            _delivery(2, 2019, 5, 4, 88, 1, 60),
            _delivery(3, 2019, 6, 1, 90, 0, 101),
            _delivery(3, 2019, 6, 2, 89, 0, 101),
            _delivery(3, 2019, 20, 6, 10, 5, 101),
            _delivery(4, 2019, 21, 1, 5, 2, 9),
        ]
    )
    out = training_rows(df)
    assert len(out) == 4
    assert out["match_id"].tolist() == [1, 1, 3, 3]
    assert out["over"].tolist() == [7, 12, 6, 20]
    assert out["runs_needed"].tolist() == [70.0, 55.0, 90.0, 10.0]
    assert "won" in out.columns


def test_training_rows_chase_ended_before_over_six():
    df = _raw(
        [
            _delivery(7, 2018, 1, 1, 60, 0, 55),
            _delivery(7, 2018, 3, 5, 48, 1, 55),
            _delivery(7, 2018, 5, 6, 40, 2, 55),
        ]
    )
    out = training_rows(df)
    assert isinstance(out, pd.DataFrame)
    assert len(out) == 0


def test_training_rows_missing_over_in_middle():
    df = _raw(
        [
            _delivery(11, 2020, 5, 6, 100, 1, 92),
            _delivery(11, 2020, 8, 1, 88, 1, 92),
            _delivery(11, 2020, 15, 2, 61, 3, 92),
        ]
    )
    out = training_rows(df)
    assert len(out) == 2
    assert out["over"].tolist() == [8, 15]
    assert out["runs_needed"].tolist() == [88.0, 61.0]


def test_training_rows_tie_scores_as_win():
    df = _raw(
        [
            _delivery(21, 2021, 10, 1, 15, 2, 15),
            _delivery(22, 2021, 10, 1, 15, 2, 22),
            _delivery(23, 2021, 10, 1, 15, 2, 14),
        ]
    )
    out = training_rows(df).sort_values("match_id").reset_index(drop=True)
    assert len(out) == 3
    assert np.asarray(out["won"]).astype(int).tolist() == [1, 1, 0]


def test_training_rows_does_not_mutate_input():
    df = _raw(
        [
            _delivery(1, 2019, 4, 2, 75, 0, 80),
            _delivery(1, 2019, 9, 3, 60, 1, 80),
            _delivery(2, 2019, 8, 1, 50, 0, 66),
        ]
    )
    snapshot = df.copy(deep=True)
    training_rows(df)
    pd.testing.assert_frame_equal(df, snapshot)


def test_fit_output_structure(sim):
    m = fit(sim["rows"].iloc[:300])
    assert isinstance(m, dict)
    assert set(MODEL_KEYS) <= set(m)
    z0 = np.asarray(m["z0"], dtype=float)
    assert z0.shape == (10,)
    assert np.isfinite(z0).all()
    for key in ("r0", "s0", "s1"):
        val = np.asarray(m[key], dtype=float)
        assert val.size == 1
        assert np.isfinite(val).all()


def test_fit_monotone_on_synthetic_data(sim):
    assert monotone_ok(fit_checked(sim["rows"]))


def test_fit_parameter_recovery(sim):
    rng = np.random.default_rng(987654321)
    u, b, w = sim["u"], sim["b"], sim["w"]
    p_true = sim["p_true"]
    won = (rng.random(u.size) < p_true).astype(int)
    recovered = fit(_rows_frame(u, b, w, won))
    truth = sim["truth"]
    np.testing.assert_allclose(
        np.asarray(recovered["z0"], dtype=float),
        np.asarray(truth["z0"], dtype=float),
        rtol=0.35,
        atol=0.15,
    )
    for key in ("r0", "s0"):
        np.testing.assert_allclose(
            _as_float(recovered[key]), _as_float(truth[key]), rtol=0.35, atol=0.15
        )
    np.testing.assert_allclose(_as_float(recovered["s1"]), _as_float(truth["s1"]), atol=0.5)
    p_rec = np.asarray(predict(recovered, u, b, w), dtype=float)
    assert float(np.max(np.abs(p_rec - p_true))) < 0.20


def test_fit_weights_none_equals_ones_and_scale_invariant(sim):
    sub = sim["rows"].iloc[:500]
    base = fit(sub)
    ones = fit(sub, weights=np.ones(len(sub)))
    scaled = fit(sub, weights=2.0 * np.ones(len(sub)))
    for other in (ones, scaled):
        np.testing.assert_allclose(
            np.asarray(other["z0"], dtype=float),
            np.asarray(base["z0"], dtype=float),
            rtol=1e-6,
            atol=1e-8,
        )
        for key in ("r0", "s0", "s1"):
            np.testing.assert_allclose(
                _as_float(other[key]), _as_float(base[key]), rtol=1e-6, atol=1e-8
            )


def test_fit_fix_s1_zero_keyword(sim):
    m = fit(sim["rows"].iloc[:500], fix_s1_zero=True)
    assert abs(_as_float(m["s1"])) < 1e-12


def test_fit_checked_produces_monotone_model(sim):
    sub = sim["rows"].iloc[:800]
    m = fit_checked(sub)
    assert set(MODEL_KEYS) <= set(m)
    assert np.asarray(m["z0"], dtype=float).shape == (10,)
    assert monotone_ok(m)
    assert _as_float(m["s1"]) >= 0.0
    m_w = fit_checked(sub, weights=np.ones(len(sub)))
    assert monotone_ok(m_w)


def test_fit_checked_recovers_monotonicity_on_adversarial_data():
    rng = np.random.default_rng(424242)
    n = 900
    u = rng.integers(1, 200, size=n).astype(float)
    b = rng.integers(1, 121, size=n).astype(float)
    w = rng.integers(0, 10, size=n)
    # More wickets lost -> more wins pushes the initial fit non-monotone.
    p = np.clip(0.05 + 0.09 * w, 0.02, 0.98)
    won = (rng.random(n) < p).astype(int)
    m = fit_checked(_rows_frame(u, b, w, won))
    assert monotone_ok(m)


def test_predict_boundary_rules(sim):
    m = sim["truth"]
    assert _as_float(predict(m, 0, 0, 10)) == 1.0
    assert _as_float(predict(m, 0, 45, 3)) == 1.0
    assert _as_float(predict(m, -7, 0, 10)) == 1.0
    assert _as_float(predict(m, 5, 0, 10)) == 0.0
    assert _as_float(predict(m, 5, 60, 11)) == 0.0
    assert _as_float(predict(m, 1, 1, 12)) == 0.0
    p = _as_float(predict(m, 40, 60, 2))
    assert 0.0 < p < 1.0


def test_predict_broadcasting(sim):
    m = sim["truth"]
    u = np.array([30.0, 0.0, 75.0])
    b = np.array([40.0, 10.0, 20.0])
    w = np.array([1, 10, 10])
    out = np.asarray(predict(m, u, b, w), dtype=float)
    assert out.shape == (3,)
    assert out[1] == 1.0
    assert out[2] == 0.0
    assert 0.0 < out[0] < 1.0
    out2 = np.asarray(predict(m, np.array([30.0, 90.0]), 40, 1), dtype=float)
    assert out2.shape == (2,)
    assert np.isfinite(out2).all()
    out3 = np.asarray(
        predict(m, np.array([[20.0, 0.0], [60.0, 80.0]]), 30, 2), dtype=float
    )
    assert out3.shape == (2, 2)
    assert out3[0, 1] == 1.0
    assert np.isfinite(_as_float(predict(m, 50.0, 30.0, 2)))


def test_predict_extreme_runs_needed(sim):
    m = sim["truth"]
    out = np.asarray(predict(m, np.array([1e6, np.inf, 1e9]), 60, 3), dtype=float)
    assert out.shape == (3,)
    assert (out == 0.0).all()
    assert np.isfinite(out).all()
    out_low = np.asarray(predict(m, np.array([-np.inf, 0.0]), 60, 3), dtype=float)
    assert (out_low == 1.0).all()


def test_monotone_ok_handcrafted_models():
    good = {"z0": np.linspace(15.0, 120.0, 10), "r0": 1.3, "s0": 10.0, "s1": 0.0}
    assert monotone_ok(good)

    bad_z0 = dict(good)
    bad_z0["z0"] = np.linspace(120.0, 15.0, 10)
    assert not monotone_ok(bad_z0)

    bad_s1_neg = dict(good, s1=-0.5)
    assert not monotone_ok(bad_s1_neg)

    bad_s1_big = dict(good, s1=50.0)
    assert not monotone_ok(bad_s1_big)


def test_monotone_ok_fitted_model(sim):
    assert monotone_ok(sim["truth"])


def test_price_zero_when_extra_wicket_changes_nothing(sim):
    real = functools.partial(predict, sim["truth"])
    flat = functools.partial(predict, _flat_model())
    assert _as_float(price(_const_fn(0.5), 42, 30, 2)) == 0.0
    assert _as_float(price(flat, 40, 30, 2)) == 0.0
    assert _as_float(price(flat, 120, 60, 5)) == 0.0
    assert _as_float(price(real, 0, 30, 3)) == 0.0
    assert _as_float(price(_step_fn, 1, 120, 0)) == 0.0
    assert _as_float(price(_step_fn, 300, 6, 0)) == 0.0


def test_price_matches_naive_minimal_search(sim):
    fn = functools.partial(predict, sim["truth"])
    for u0, b0, w0 in [
        (40, 60, 1),
        (80, 30, 4),
        (120, 50, 6),
        (25, 100, 2),
        (60, 90, 0),
        (150, 20, 7),
    ]:
        got = _as_float(price(fn, u0, b0, w0))
        expected = _brute_price(fn, u0, b0, w0)
        if np.isnan(expected):
            assert np.isnan(got)
        else:
            assert got == expected


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (1.5, 2),
        (10.0, 10),
        (50.5, 51),
        (100.0, 100),
        (200.0, 200),
    ],
)
def test_price_equals_ceil_of_wicket_run_value(step, expected):
    rn = 250.0
    assert _as_float(price(_wicket_fn(step, k=100.0), rn, 40, 3)) == expected


def test_price_independent_of_runs_needed_when_s1_zero(sim):
    m0 = fit(sim["rows"], fix_s1_zero=True)
    assert abs(_as_float(m0["s1"])) < 1e-12
    fn = functools.partial(predict, m0)
    for b0, w0 in [(30, 2), (60, 4), (90, 6)]:
        assert _as_float(price(fn, 60, b0, w0)) == _as_float(price(fn, 110, b0, w0))


def test_price_nan_at_wickets_nine_and_ten(sim):
    fn = functools.partial(predict, sim["truth"])
    assert np.isnan(_as_float(price(fn, 50, 30, 9)))
    assert np.isnan(_as_float(price(fn, 50, 30, 10)))


def test_price_nan_when_price_exceeds_max_extra():
    assert np.isnan(_as_float(price(_wicket_fn(2.0), 60, 40, 3, max_extra=1)))
    big = _wicket_fn(500.0, k=100.0)
    assert np.isnan(_as_float(price(big, 1000, 50, 3)))


def test_price_minimality_postcondition(sim):
    fn = functools.partial(predict, sim["truth"])
    for u0, b0, w0 in [
        (40, 60, 1),
        (80, 30, 4),
        (120, 50, 6),
        (25, 100, 2),
        (60, 90, 0),
        (150, 20, 7),
        (35, 45, 3),
    ]:
        x = _as_float(price(fn, u0, b0, w0))
        if np.isnan(x):
            continue
        assert float(x).is_integer()
        assert 0.0 <= x <= 200.0
        if x > 0:
            base = _as_float(fn(u0, b0, w0))
            assert _as_float(fn(u0 - x, b0, w0 + 1)) >= base
            assert _as_float(fn(u0 - x + 1, b0, w0 + 1)) < base


def _season_frame():
    rng = np.random.default_rng(777)
    deliveries = []
    match_id = 0
    for season in (2018, 2019, 2020):
        for _ in range(10):
            match_id += 1
            runs_needed = int(rng.integers(35, 175))
            wickets = int(rng.integers(0, 8))
            last_rn = max(runs_needed - 18, 1)
            runs_total = last_rn + 10 if match_id % 2 == 0 else last_rn - 10
            deliveries.append(
                _delivery(match_id, season, 3, 4, runs_needed + 12, wickets, runs_total)
            )
            deliveries.append(
                _delivery(match_id, season, 7, 2, runs_needed, wickets, runs_total)
            )
            deliveries.append(
                _delivery(
                    match_id,
                    season,
                    14,
                    5,
                    max(runs_needed - 18, 1),
                    min(wickets + 2, 9),
                    runs_total,
                )
            )
    return _raw(deliveries)


def test_evaluate_leave_one_season_out_metrics():
    df = _season_frame()
    ev = evaluate(df)
    assert isinstance(ev, dict)
    assert {"cal5", "cal10", "brier", "brier_linear", "pass"} <= set(ev)
    for key in ("cal5", "cal10", "brier", "brier_linear"):
        val = _as_float(ev[key])
        assert np.isfinite(val)
        assert 0.0 <= val <= 1.0
    assert ev["pass"] in (True, False)
    again = evaluate(df)
    for key in ("cal5", "cal10", "brier", "brier_linear"):
        assert _as_float(again[key]) == pytest.approx(_as_float(ev[key]), abs=1e-12)


def _two_match_rows():
    u = np.array([45.0, 70.0, 95.0, 120.0, 30.0, 55.0, 85.0, 140.0])
    b = np.array([90.0, 60.0, 36.0, 18.0, 100.0, 72.0, 48.0, 24.0])
    w = np.array([1, 2, 3, 4, 0, 3, 5, 7])
    won = np.array([1, 1, 0, 0, 1, 0, 0, 1])
    match_id = np.array([101, 101, 101, 101, 202, 202, 202, 202])
    return _rows_frame(u, b, w, won, match_id=match_id)


def test_bootstrap_resamples_whole_matches():
    rows = _two_match_rows()
    models = bootstrap(rows, n=6, seed=3)
    assert isinstance(models, list)
    assert len(models) == 6
    a_only = rows.loc[np.asarray(rows["match_id"]) == 101]
    b_only = rows.loc[np.asarray(rows["match_id"]) == 202]
    candidates = [fit(a_only), fit(b_only), fit(rows)]
    for m in models:
        assert set(MODEL_KEYS) <= set(m)
        assert any(_params_close(m, cand) for cand in candidates)


def test_bootstrap_deterministic_given_seed():
    rows = _two_match_rows()
    first = bootstrap(rows, n=4, seed=9)
    second = bootstrap(rows, n=4, seed=9)
    assert len(first) == len(second) == 4
    for m1, m2 in zip(first, second):
        assert _params_close(m1, m2)
