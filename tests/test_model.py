import numpy as np
import pandas as pd
import pytest

from swappoint.features import BUCKETS, bucket_index, prepare
from swappoint.model import (
    fit,
    load,
    save,
    season_coef_for,
    shrink,
)


REQUIRED_COLUMNS = [
    "match_id",
    "season",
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
    "player_out",
    "is_wicket",
    "runs_needed",
    "legal_balls_left",
    "wickets_lost",
    "batter_runs",
    "batter_balls",
]


def _row(**overrides):
    row = {
        "match_id": "m0",
        "season": 2009,
        "over": 0,
        "ball_seq": 1,
        "striker": "striker",
        "non_striker": "non_striker",
        "bowler": "bowler",
        "runs_batter": 0,
        "runs_extras": 0,
        "runs_total": 0,
        "wides": 0,
        "noballs": 0,
        "byes": 0,
        "legbyes": 0,
        "penalty": 0,
        "legal": 1,
        "player_out": "",
        "is_wicket": 0,
        "runs_needed": 60,
        "legal_balls_left": 60,
        "wickets_lost": 0,
        "batter_runs": 0,
        "batter_balls": 0,
    }
    row.update(overrides)
    return row


def _make_toy_df():
    """Three seasons, two matches per season, and all seven legal classes."""
    rows = []
    pattern = [0, 1, 2, 0, 0, 4, 6, 0, 1, 3, 0, 0, 2, 4, 6, 0, 0, 1]

    for season_number, season in enumerate((2009, 2010, 2011)):
        for match_number in range(2):
            match_id = f"m{season}_{match_number}"
            striker = f"s{season}_{match_number}"

            for i in range(18):
                over = i // 6
                row = _row(
                    match_id=match_id,
                    season=season,
                    over=over,
                    ball_seq=i % 6 + 1,
                    striker=striker,
                    non_striker=f"ns{match_number}",
                    bowler=f"bw{match_number}",
                    runs_needed=80 - 2 * i - 12 * match_number - 4 * season_number,
                    legal_balls_left=120 - i,
                    wickets_lost=over,
                    batter_runs=i // 2,
                    batter_balls=i,
                )

                if i == 4:
                    row.update(legal=0, wides=1, runs_extras=1, runs_total=1)
                elif i == 10:
                    row.update(legal=0, noballs=1, runs_extras=1, runs_total=1)
                elif i == 16:
                    row.update(is_wicket=1, player_out=striker)
                else:
                    runs = pattern[i]
                    # Make the two matches materially different for weighting tests.
                    if match_number == 1 and i in (0, 3, 7):
                        runs = 6
                    elif match_number == 1 and i in (1, 8):
                        runs = 0
                    row.update(runs_batter=runs, runs_total=runs)

                    if match_number == 0 and i == 0:
                        row.update(runs_extras=1, runs_total=1, byes=1)
                    elif match_number == 0 and i == 7:
                        row.update(runs_extras=2, runs_total=2, legbyes=2)

                rows.append(row)

    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


def _predict(
    model,
    *,
    over,
    balls_faced,
    rrr,
    wkts,
    season,
    batter_eff=None,
    match_eff=None,
):
    over, balls_faced, rrr, wkts, season = np.broadcast_arrays(
        over, balls_faced, rrr, wkts, season
    )
    over = np.atleast_1d(over).ravel().astype(int)
    balls_faced = np.atleast_1d(balls_faced).ravel().astype(int)
    rrr = np.atleast_1d(rrr).ravel().astype(float)
    wkts = np.atleast_1d(wkts).ravel().astype(int)
    season = np.atleast_1d(season).ravel().astype(int)
    n = len(over)

    if batter_eff is None:
        batter_eff = np.zeros((n, 2), dtype=float)
    if match_eff is None:
        match_eff = np.zeros((n, 2), dtype=float)

    if len(np.unique(season)) == 1:
        return model.probs(
            over, balls_faced, rrr, wkts, int(season[0]),
            np.asarray(batter_eff, dtype=float), np.asarray(match_eff, dtype=float),
        )
    return np.vstack([
        model.probs(
            over[i : i + 1], balls_faced[i : i + 1], rrr[i : i + 1], wkts[i : i + 1],
            int(season[i]), np.asarray(batter_eff, dtype=float)[i : i + 1], np.asarray(match_eff, dtype=float)[i : i + 1],
        )
        for i in range(n)
    ])


def _probe_probs(model, seasons=(2009, 2010, 2011)):
    season = np.asarray(seasons, dtype=int)
    n = len(season)
    return _predict(
        model,
        over=np.arange(n) % 3,
        balls_faced=np.linspace(0, 30, n).astype(int),
        rrr=np.linspace(4.0, 12.0, n),
        wkts=np.arange(n) % 3,
        season=season,
    )


def _randomize_rows(df, mask, rng, excluded):
    for column in df.columns:
        if column in excluded:
            continue
        values = df.loc[mask, column].to_numpy(copy=True)
        df.loc[mask, column] = rng.permutation(values)


@pytest.fixture(scope="module")
def toy_df():
    return _make_toy_df()


@pytest.fixture(scope="module")
def toy_model(toy_df):
    return fit(toy_df.copy(), seasons=[2009, 2010, 2011])


def test_buckets_and_prepare_outcome_mapping():
    assert BUCKETS == (0, 5, 10, 20, 30)

    edges = np.array([0, 4, 5, 9, 10, 19, 20, 29, 30, 100, -1])
    expected = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 0])
    np.testing.assert_array_equal(bucket_index(edges), expected)
    np.testing.assert_array_equal(bucket_index(pd.Series(edges)), expected)
    assert bucket_index(-1) == 0
    assert bucket_index(30) == 4

    rows = [
        _row(runs_batter=runs, runs_total=runs, ball_seq=runs + 1)
        for runs in range(7)
    ]
    rows.extend(
        [
            _row(
                ball_seq=8,
                is_wicket=1,
                player_out="striker",
            ),
            _row(
                ball_seq=9,
                legal=0,
                wides=1,
                runs_extras=1,
                runs_total=1,
                is_wicket=1,
                player_out="striker",
            ),
            _row(
                ball_seq=10,
                legal=0,
                noballs=1,
                runs_extras=1,
                runs_total=1,
                is_wicket=1,
                player_out="striker",
            ),
            _row(ball_seq=11, legal=0),
        ]
    )
    prepared = prepare(pd.DataFrame(rows))
    assert prepared["y"].tolist() == [0, 1, 2, 3, 4, 4, 5, 6, -1, -1, -1]


def test_prepare_rrr_seven_ball_over_penalty_and_empty():
    rows = [
        _row(runs_needed=-12, legal_balls_left=30),
        _row(runs_needed=0, legal_balls_left=30, ball_seq=2),
        _row(
            over=0,
            ball_seq=7,
            runs_needed=2,
            legal_balls_left=1,
        ),
        _row(runs_needed=100, legal_balls_left=1, ball_seq=3),
        _row(runs_needed=1, legal_balls_left=0, ball_seq=4),
        _row(
            runs_batter=2,
            runs_extras=5,
            runs_total=7,
            penalty=5,
            runs_needed=30,
            legal_balls_left=60,
            ball_seq=5,
        ),
    ]
    prepared = prepare(pd.DataFrame(rows))

    np.testing.assert_allclose(
        prepared["rrr"].to_numpy(),
        [0.0, 0.0, 12.0, 36.0, 6.0, 3.0],
        atol=1e-12,
        rtol=0,
    )
    assert prepared.iloc[2]["rrr"] == 12.0
    assert prepared.iloc[-1]["y"] == 2
    assert prepared.iloc[-1]["runs_total"] == 7
    assert prepared.iloc[-1]["runs_needed"] == 30
    assert prepared.iloc[-1]["y"] in range(7)

    empty = _make_toy_df().iloc[:0].copy()
    empty_prepared = prepare(empty)
    assert empty_prepared.empty
    assert {"y", "rrr", "bucket"}.issubset(empty_prepared.columns)
    assert len(empty_prepared) == 0


def test_probs_shape_dtype_and_normalization(toy_model):
    probabilities = _probe_probs(
        toy_model, seasons=(2009, 2010, 2011, 2009, 2011)
    )
    assert probabilities.shape == (5, 7)
    assert probabilities.dtype == np.float64
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(5),
        atol=1e-9,
        rtol=0,
    )


def test_synthetic_probability_recovery():
    rng = np.random.default_rng(20240817)
    n_matches = 50
    balls_per_match = 100
    n = n_matches * balls_per_match

    # Exactly 30% wickets and 70% dots within every match, randomly ordered.
    wicket = np.zeros((n_matches, balls_per_match), dtype=bool)
    wicket[:, :30] = True
    for match_wickets in wicket:
        rng.shuffle(match_wickets)
    wicket = wicket.ravel()

    df = pd.DataFrame(
        {
            "match_id": np.repeat(
                [f"recovery_{i}" for i in range(n_matches)], balls_per_match
            ),
            "season": np.full(n, 2020, dtype=int),
            "over": np.full(n, 5, dtype=int),
            "ball_seq": np.tile(np.arange(balls_per_match) % 6 + 1, n_matches),
            "striker": np.full(n, "recovery_batter", dtype=object),
            "non_striker": np.full(n, "recovery_partner", dtype=object),
            "bowler": np.full(n, "recovery_bowler", dtype=object),
            "runs_batter": np.zeros(n, dtype=int),
            "runs_extras": np.zeros(n, dtype=int),
            "runs_total": np.zeros(n, dtype=int),
            "wides": np.zeros(n, dtype=int),
            "noballs": np.zeros(n, dtype=int),
            "byes": np.zeros(n, dtype=int),
            "legbyes": np.zeros(n, dtype=int),
            "penalty": np.zeros(n, dtype=int),
            "legal": np.ones(n, dtype=int),
            "player_out": np.where(wicket, "recovery_batter", ""),
            "is_wicket": wicket.astype(int),
            "runs_needed": np.full(n, 48.0),
            "legal_balls_left": np.full(n, 36, dtype=int),
            "wickets_lost": np.zeros(n, dtype=int),
            "batter_runs": np.zeros(n, dtype=int),
            "batter_balls": np.full(n, 10, dtype=int),
        }
    )
    assert len(df) == 5000
    assert df["legal"].sum() == 5000

    model = fit(df, seasons=[2020])
    probabilities = _predict(
        model,
        over=np.full(4, 5),
        balls_faced=np.full(4, 10),
        rrr=np.full(4, 8.0),
        wkts=np.zeros(4, dtype=int),
        season=np.full(4, 2020),
    )

    np.testing.assert_allclose(probabilities[:, 6], 0.3, atol=0.01, rtol=0)
    np.testing.assert_allclose(probabilities[:, 0], 0.7, atol=0.01, rtol=0)
    assert np.max(np.abs(probabilities[:, 1:6])) < 0.01


def test_excluded_season_cannot_leak(toy_df):
    excluded_season = 2010
    seasons = [2009, 2011]
    original_train = (
        toy_df.loc[toy_df["season"] != excluded_season]
        .reset_index(drop=True)
        .copy()
    )
    first = fit(original_train.copy(), seasons=seasons)

    rewritten = toy_df.copy()
    held_out = rewritten["season"] == excluded_season
    _randomize_rows(
        rewritten,
        held_out,
        np.random.default_rng(8712),
        excluded={"match_id", "season"},
    )
    assert not rewritten.loc[held_out].equals(toy_df.loc[held_out])

    second_train = (
        rewritten.loc[rewritten["season"] != excluded_season]
        .reset_index(drop=True)
        .copy()
    )
    second = fit(second_train, seasons=seasons)

    np.testing.assert_allclose(
        _probe_probs(first, seasons=(2009, 2011, 2010, 2009)),
        _probe_probs(second, seasons=(2009, 2011, 2010, 2009)),
        atol=1e-12,
        rtol=0,
    )


def test_future_balls_cannot_leak_into_match_effect(toy_df, toy_model):
    match_id = toy_df["match_id"].iloc[0]
    match = toy_df.loc[toy_df["match_id"] == match_id].copy()
    cutoff = 1

    first = toy_model.match_effect(match.loc[match["over"] < cutoff].copy())

    rewritten = match.copy()
    suffix = rewritten["over"] >= cutoff
    _randomize_rows(
        rewritten,
        suffix,
        np.random.default_rng(917),
        excluded={"match_id", "season", "over"},
    )
    second = toy_model.match_effect(
        rewritten.loc[rewritten["over"] < cutoff].copy()
    )

    for first_part, second_part in zip(first, second):
        np.testing.assert_allclose(
            first_part, second_part, atol=1e-12, rtol=0
        )


def test_shrink_helper():
    n = 37
    residual = 0.2
    residuals = np.full(n, residual)
    assert shrink(residuals.sum(), n, 100) == pytest.approx(
        residual * n / (n + 100)
    )
    assert shrink(0.0, 0, 100) == 0.0


def test_integer_match_weight_equals_row_duplication(toy_df):
    base = toy_df.loc[toy_df["season"] == 2009].reset_index(drop=True).copy()
    match_id = base["match_id"].iloc[0]

    weights = {mid: 1.0 for mid in base["match_id"].unique()}
    weights[match_id] = 2
    weighted = fit(base.copy(), seasons=[2009], match_weights=weights)
    duplicated_df = pd.concat(
        [base, base.loc[base["match_id"] == match_id]],
        ignore_index=True,
    )
    duplicated = fit(duplicated_df, seasons=[2009])

    np.testing.assert_allclose(
        _probe_probs(weighted, seasons=(2009, 2009, 2009)),
        _probe_probs(duplicated, seasons=(2009, 2009, 2009)),
        atol=1e-6,
        rtol=0,
    )


def test_zero_weight_match_equals_dropping_match(toy_df):
    base = toy_df.loc[toy_df["season"] == 2009].reset_index(drop=True).copy()
    match_id = base["match_id"].iloc[0]

    weights = {mid: 1.0 for mid in base["match_id"].unique()}
    weights[match_id] = 0.0
    weighted = fit(
        base.copy(),
        seasons=[2009],
        match_weights=weights,
    )
    dropped_df = base.loc[base["match_id"] != match_id].reset_index(drop=True)
    dropped = fit(dropped_df, seasons=[2009])

    np.testing.assert_allclose(
        _probe_probs(weighted, seasons=(2009, 2009, 2009)),
        _probe_probs(dropped, seasons=(2009, 2009, 2009)),
        atol=1e-12,
        rtol=0,
    )


def test_season_coefficient_interpolation_and_boundaries():
    train_seasons = [2009, 2011]
    coefficients = np.vstack([np.full(7, 1.0), np.full(7, 3.0)])

    for season, expected in ((2010, 2.0), (2008, 1.0), (2012, 3.0)):
        result = season_coef_for(season, train_seasons, coefficients)
        assert result.shape == (7,)
        np.testing.assert_allclose(result, np.full(7, expected))


def test_unseen_batter_and_unseen_wickets_level(toy_df, toy_model):
    effect = toy_model.batter_effect(["a-batter-never-seen-in-training"])
    assert effect.shape == (1, 2)
    np.testing.assert_array_equal(effect, np.zeros((1, 2)))

    assert set(toy_df["wickets_lost"].unique()) == {0, 1, 2}
    probabilities = _predict(
        toy_model,
        over=np.array([0, 2]),
        balls_faced=np.array([0, 12]),
        rrr=np.array([6.0, 9.0]),
        wkts=np.array([9, 9]),
        season=np.array([2009, 2011]),
    )
    assert probabilities.shape == (2, 7)
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(
        probabilities.sum(axis=1), 1.0, atol=1e-9, rtol=0
    )


def test_absent_class_has_zero_probability(toy_df):
    base = toy_df.loc[toy_df["season"] == 2009].reset_index(drop=True).copy()
    prepared = prepare(base.copy())
    train = base.loc[prepared["y"].to_numpy() != 3].reset_index(drop=True)
    assert 3 not in prepare(train.copy())["y"].unique()

    model = fit(train, seasons=[2009])
    probabilities = _probe_probs(model, seasons=(2009, 2009, 2009))
    assert probabilities.shape == (3, 7)
    np.testing.assert_allclose(probabilities[:, 3], 0.0, atol=1e-10, rtol=0)


def test_empty_match_effect_uses_prior(toy_df, toy_model):
    mean, sd = toy_model.match_effect(toy_df.iloc[:0].copy())
    assert mean.shape == (2,)
    assert sd.shape == (2,)
    np.testing.assert_array_equal(mean, np.zeros(2))
    np.testing.assert_allclose(
        sd,
        np.sqrt(np.asarray(toy_model.var_resid, dtype=float) / 60.0),
        atol=1e-12,
        rtol=0,
    )


def test_no_start_no_batter_ignores_bucket_and_batter_effect(toy_df):
    base = toy_df.loc[toy_df["season"] == 2009].reset_index(drop=True).copy()
    model = fit(
        base,
        seasons=[2009],
        variant="no_start_no_batter",
    )
    arguments = {
        "over": np.array([0, 1, 2]),
        "balls_faced": np.array([0, 4, 10]),
        "rrr": np.array([4.0, 8.0, 12.0]),
        "wkts": np.array([0, 1, 2]),
        "season": np.array([2009, 2009, 2009]),
    }
    reference = _predict(model, **arguments)

    changed_buckets = dict(arguments)
    changed_buckets["balls_faced"] = np.array([30, 100, 5])
    np.testing.assert_allclose(
        reference,
        _predict(model, **changed_buckets),
        atol=1e-12,
        rtol=0,
    )

    np.testing.assert_allclose(
        reference,
        _predict(
            model,
            **arguments,
            batter_eff=np.array([[4.0, -3.0], [-2.0, 5.0], [1.0, 1.0]]),
        ),
        atol=1e-12,
        rtol=0,
    )


def test_extras_keys_and_probability_distributions(toy_model):
    required = {
        "p_illegal",
        "illegal",
        "illegal_p",
        "dot_runs",
        "dot_p",
        "p_five",
        "wkt_runs",
        "wkt_p",
        "p_nonstriker_out",
        "p_new_takes_strike",
    }
    assert required.issubset(toy_model.extras)

    for support_key, probability_key in (
        ("illegal", "illegal_p"),
        ("dot_runs", "dot_p"),
        ("wkt_runs", "wkt_p"),
    ):
        support = np.asarray(toy_model.extras[support_key])
        probabilities = np.asarray(
            toy_model.extras[probability_key], dtype=float
        )
        assert support.ndim == (2 if support_key == "illegal" else 1)
        assert support.shape[0] == probabilities.size
        assert probabilities.size > 0
        assert np.isfinite(probabilities).all()
        assert (probabilities >= -1e-12).all()
        assert probabilities.sum() == pytest.approx(1.0, abs=1e-12)

    for key in (
        "p_illegal",
        "p_five",
        "p_nonstriker_out",
        "p_new_takes_strike",
    ):
        probability = np.asarray(toy_model.extras[key], dtype=float)
        assert np.isfinite(probability).all()
        assert ((probability >= 0.0) & (probability <= 1.0)).all()


def test_save_load_roundtrip(toy_model, tmp_path):
    path = tmp_path / "model.bin"
    save(toy_model, str(path))
    restored = load(str(path))

    expected = _probe_probs(
        toy_model, seasons=(2009, 2010, 2011, 2012)
    )
    actual = _probe_probs(restored, seasons=(2009, 2010, 2011, 2012))
    assert np.array_equal(actual, expected)
