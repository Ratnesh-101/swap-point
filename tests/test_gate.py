"""Tests for swappoint.gate and swappoint.bootstrap."""

import numpy as np
import pandas as pd
import pytest

from swappoint import bootstrap, gate

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _flags_df() -> pd.DataFrame:
    """Flag-gate fixture.

    Rows are grouped per match id and the match ids appear in sorted order, so
    any groupby output order matches appearance order. Matches E and F list
    their over=2 row *before* their over=1 row: the qualifying row is never the
    minimum-over row, which is what distinguishes ``flags`` from
    ``flags_first``.
    """
    return pd.DataFrame(
        {
            "match_id": ["A", "B", "C", "D", "E", "E", "F", "F"],
            "over": [1, 1, 1, 1, 2, 1, 2, 1],
            "gain": [0.05, 0.02, 0.02, 0.01, 0.03, 0.00, 0.05, 0.00],
            "p5": [np.nan, 0.0, 0.001, 0.9, 0.1, 0.5, 0.3, 0.5],
        }
    )


def _gate_a_df(seasons, p_model, p_base, won) -> pd.DataFrame:
    """Build a gate_a fixture with exactly one row per match, so per-match
    innings weighting (if applied internally) cannot change the metrics."""
    n = len(won)
    return pd.DataFrame(
        {
            "match_id": [f"M{i:03d}" for i in range(n)],
            "season": list(seasons),
            "p_model": list(p_model),
            "p_base": list(p_base),
            "won": list(won),
        }
    )


# ---------------------------------------------------------------------------
# bootstrap.weights / bootstrap.p5
# ---------------------------------------------------------------------------


def test_bootstrap_weights_deterministic_per_b_and_seed():
    match_ids = [f"M{i:02d}" for i in range(20)]
    first = bootstrap.weights(match_ids, 50, 0)
    again = bootstrap.weights(match_ids, 50, 0)
    assert isinstance(first, dict)
    assert first == again  # deterministic per (b, seed)
    assert sum(first.values()) == len(match_ids)
    assert set(first.keys()) <= set(match_ids)
    assert all(isinstance(v, (int, np.integer)) for v in first.values())


def test_bootstrap_weights_differ_across_b():
    match_ids = [f"M{i:02d}" for i in range(20)]
    small = bootstrap.weights(match_ids, 25, 0)
    large = bootstrap.weights(match_ids, 500, 0)
    assert small != large  # a different b must not reproduce the same weights
    assert sum(small.values()) == len(match_ids)
    assert sum(large.values()) == len(match_ids)


def test_bootstrap_p5_matches_numpy_linear_percentile():
    gains = [0.01, -0.02, 0.03, 0.0, 0.05, -0.01, 0.02, 0.04]
    expected = float(np.percentile(np.asarray(gains, dtype=float), 5, method="linear"))
    out = bootstrap.p5(gains)
    assert isinstance(out, float)
    assert out == pytest.approx(expected)


def test_bootstrap_p5_accepts_ndarray():
    gains = np.array([0.2, 0.1, 0.4, 0.3, 0.5, -0.1, 0.0])
    expected = float(np.percentile(gains, 5, method="linear"))
    assert bootstrap.p5(gains) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# gate.innings_weights / gate.brier / gate.calibration_error
# ---------------------------------------------------------------------------


def test_innings_weights_each_match_sums_to_one():
    weights = gate.innings_weights(["A", "A", "A", "B"])
    assert isinstance(weights, np.ndarray)
    assert weights.shape == (4,)
    # 'A' rows share 1/3 each and sum to 1.0; the single 'B' row weighs 1.0.
    assert weights[0] == pytest.approx(1.0 / 3.0)
    assert weights[1] == pytest.approx(1.0 / 3.0)
    assert weights[2] == pytest.approx(1.0 / 3.0)
    assert weights[3] == pytest.approx(1.0)
    assert weights[:3].sum() == pytest.approx(1.0)
    assert weights[3:].sum() == pytest.approx(1.0)


def test_innings_weights_accepts_series_and_ndarray():
    expected = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0])
    assert np.allclose(gate.innings_weights(pd.Series(["A", "A", "A", "B"])), expected)
    assert np.allclose(gate.innings_weights(np.array(["A", "A", "A", "B"])), expected)


def test_brier_unweighted_mean():
    assert gate.brier([0.5, 0.5], [0, 1]) == pytest.approx(0.25)


def test_brier_weighted_mean():
    p = [0.0, 1.0]
    y = [0, 0]
    assert gate.brier(p, y) == pytest.approx(0.5)
    # Weighted mean: (0**2 * 1 + 1**2 * 3) / (1 + 3) = 0.75, not the plain 0.5.
    assert gate.brier(p, y, w=[1.0, 3.0]) == pytest.approx(0.75)


def test_calibration_error_zero_when_constant_p_matches_base_rate():
    # All predictions 0.3 against a 3/10 base rate: perfectly calibrated.
    p = np.full(10, 0.3)
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    assert gate.calibration_error(p, y) == pytest.approx(0.0)


def test_calibration_error_for_underconfident_constant_p():
    # All predictions 0.1 against a 2/10 base rate: error is |0.1 - 0.2| = 0.1.
    p = np.full(10, 0.1)
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    assert gate.calibration_error(p, y) == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# gate.gate_a
# ---------------------------------------------------------------------------


def test_gate_a_passes_and_post2023_is_none_without_recent_seasons():
    won = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    df = _gate_a_df(
        seasons=[2020, 2021, 2022, 2021, 2022, 2020, 2021, 2022, 2021, 2022],
        p_model=[float(v) for v in won],  # perfect model: brier 0, cal5 0
        p_base=[0.5] * 10,  # baseline: brier 0.25
        won=won,
    )
    out = gate.gate_a(df)
    assert isinstance(out, dict)
    assert set(out) == {"brier_model", "brier_base", "cal5", "cal10", "pass", "post2023"}
    assert out["brier_model"] == pytest.approx(0.0)
    assert out["brier_base"] == pytest.approx(0.25)
    assert out["cal5"] == pytest.approx(0.0)
    assert out["cal10"] == pytest.approx(0.0)
    assert out["pass"]  # brier gap -0.25 <= 0.005 and cal5 0.0 <= 0.04
    assert out["post2023"] is None  # every season < 2023


def test_gate_a_fails_on_brier_gap_even_with_good_calibration():
    won = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    df = _gate_a_df(
        seasons=[2020] * 10,
        p_model=[0.5] * 10,  # calibrated (mean p == mean y) but brier 0.25
        p_base=[float(v) for v in won],  # perfect baseline: brier 0
        won=won,
    )
    out = gate.gate_a(df)
    assert out["brier_model"] == pytest.approx(0.25)
    assert out["brier_base"] == pytest.approx(0.0)
    assert out["brier_model"] - out["brier_base"] > 0.005
    assert out["cal5"] == pytest.approx(0.0)  # calibration alone would pass
    assert not out["pass"]
    assert out["post2023"] is None


def test_gate_a_fails_on_calibration_error_despite_small_brier_gap():
    df = _gate_a_df(
        seasons=[2022] * 10,
        p_model=[0.1] * 10,  # overconfident vs all-zero outcomes: cal5 = 0.1
        p_base=[0.08] * 10,  # brier gap is only 0.01 - 0.0064 = 0.0036
        won=[0] * 10,
    )
    out = gate.gate_a(df)
    assert out["brier_model"] == pytest.approx(0.01)
    assert out["brier_base"] == pytest.approx(0.0064)
    assert out["brier_model"] - out["brier_base"] <= 0.005
    assert out["cal5"] > 0.04
    assert not out["pass"]
    assert out["post2023"] is None


def test_gate_a_post2023_block_present_with_recent_seasons():
    seasons = [2021, 2021, 2022, 2022, 2023, 2023, 2023, 2023, 2024, 2024, 2024, 2024]
    won = [0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]
    p_model = [0.0, 0.0, 1.0, 1.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]
    df = _gate_a_df(seasons=seasons, p_model=p_model, p_base=[0.5] * 12, won=won)
    out = gate.gate_a(df)
    post = out["post2023"]
    assert isinstance(post, dict)
    assert "pass" not in post
    for key in ("brier_model", "brier_base", "cal5", "cal10", "cal5_se"):
        assert key in post
    cal5_se = float(post["cal5_se"])
    assert np.isfinite(cal5_se)
    assert cal5_se >= 0.0


# ---------------------------------------------------------------------------
# gate.flags / gate.flags_first
# ---------------------------------------------------------------------------


def test_flags_true_if_any_row_qualifies():
    result = gate.flags(_flags_df())
    assert isinstance(result, pd.Series)
    assert [bool(v) for v in result.values] == [
        False,  # A: gain >= 0.02 but p5 is NaN -> NaN p5 never flags
        False,  # B: p5 == 0.0 -> strict p5 > 0 fails even with gain == 0.02
        True,   # C: gain == 0.02 (inclusive) and p5 > 0
        False,  # D: gain < 0.02
        True,   # E: the over=2 row qualifies (ANY row is enough)
        True,   # F: the over=2 row qualifies
    ]


def test_flags_first_only_checks_minimum_over():
    result = gate.flags_first(_flags_df())
    assert isinstance(result, pd.Series)
    assert [bool(v) for v in result.values] == [
        False,  # A: min-over row has NaN p5
        False,  # B: min-over row has p5 == 0.0
        True,   # C: min-over row qualifies
        False,  # D: gain < 0.02
        False,  # E: only the over=2 row qualifies; minimum over is 1
        False,  # F: only the over=2 row qualifies; minimum over is 1
    ]


# ---------------------------------------------------------------------------
# gate.gate_b
# ---------------------------------------------------------------------------


def test_gate_b_passes_when_real_rate_dominates_pooled_null_rate():
    real = pd.Series([True] * 60 + [False] * 940)  # rate = 0.06
    # Two null replicates pooling to 60 flagged / 2000 non-positive -> 0.03.
    nulls = [
        (pd.Series([True] * 20 + [False] * 980), pd.Series([True] * 1000)),
        (pd.Series([True] * 40 + [False] * 960), pd.Series([True] * 1000)),
    ]
    out = gate.gate_b(real, nulls)
    assert isinstance(out, dict)
    assert out["informative"]  # null_rate 0.03 > 0
    assert out["pass"]  # 0.06 >= 0.05 and 0.06 >= 2 * 0.03


def test_gate_b_fails_when_null_rate_exceeds_half_the_real_rate():
    real = pd.Series([True] * 60 + [False] * 940)  # rate = 0.06
    # 1000 non-positive matches, 31 flagged -> null_rate = 0.031.
    nulls = [(pd.Series([True] * 31 + [False] * 969), pd.Series([True] * 1000))]
    out = gate.gate_b(real, nulls)
    assert out["informative"]
    assert not out["pass"]  # 0.06 < 2 * 0.031 = 0.062


def test_gate_b_fails_and_is_uninformative_when_null_rate_is_zero():
    real = pd.Series([True] * 49 + [False] * 951)  # rate = 0.049 < 0.05
    nulls = [(pd.Series([False] * 1000), pd.Series([True] * 1000))]  # null_rate = 0.0
    out = gate.gate_b(real, nulls)
    assert not out["informative"]
    assert not out["pass"]


def test_gate_b_raises_when_pooled_true_nonpos_is_zero():
    real = pd.Series([True, False, False])
    nulls = [(pd.Series([False, True, False]), pd.Series([False, False, False]))]
    with pytest.raises(ValueError):
        gate.gate_b(real, nulls)


def test_gate_b_raises_on_empty_real():
    real = pd.Series([], dtype=bool)
    nulls = [(pd.Series([True]), pd.Series([True]))]
    with pytest.raises(ValueError):
        gate.gate_b(real, nulls)
