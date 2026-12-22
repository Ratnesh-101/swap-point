"""Regression tests for three swappoint fixes:
1. match_effect incorporates the batter effect (and not in the no_batter variant).
2. Model.probs is fully vectorised (fast, parity with row-by-row, handles n=0).
3. prepare handles "retired out" (runs class, not wicket; illegal => -1) and fit.extras.

Run with: pytest tests/test_model_fixes.py
"""

import time

import numpy as np
import pandas as pd

from swappoint.features import prepare
from swappoint.model import fit

COLS = [
    "match_id", "season", "over", "ball_seq", "striker", "non_striker", "bowler",
    "runs_batter", "runs_extras", "runs_total", "wides", "noballs", "byes",
    "legbyes", "penalty", "legal", "player_out", "is_wicket", "runs_needed",
    "legal_balls_left", "wickets_lost", "batter_runs", "batter_balls", "wicket_type",
]


def _ball(**kw):
    row = dict(
        match_id=1, season=2020, over=1, ball_seq=1,
        striker="b1", non_striker="b2", bowler="bw1",
        runs_batter=0, runs_extras=0, runs_total=0,
        wides=0, noballs=0, byes=0, legbyes=0, penalty=0,
        legal=1, player_out="", is_wicket=0,
        runs_needed=36, legal_balls_left=120, wickets_lost=0,
        batter_runs=0, batter_balls=1, wicket_type=np.nan,
    )
    row.update(kw)
    return row


def _df(rows):
    return pd.DataFrame(rows, columns=COLS)


def _one_y(row):
    return int(prepare(_df([row]))["y"].iloc[0])


def _synthetic_df():
    """20 rows, one match, season 2020, covering all 7 classes y=0..6."""
    templates = [
        dict(runs_batter=0),                                        # y=0
        dict(runs_batter=1, runs_total=1),                          # y=1
        dict(runs_batter=2, runs_total=2),                          # y=2
        dict(runs_batter=3, runs_total=3),                          # y=3
        dict(runs_batter=4, runs_total=4),                          # y=4
        dict(runs_batter=6, runs_total=6),                          # y=5
        dict(is_wicket=1, wicket_type="bowled", player_out="b1"),   # y=6
    ]
    return _df([
        _ball(ball_seq=i + 1, over=1 + i // 6, striker=f"b{i % 3}", **templates[i % 7])
        for i in range(20)
    ])


def test_match_effect_uses_batter_effect():
    df = _synthetic_df()
    model = fit(df, seasons=[2020])

    # i % 3 (batters) and i % 7 (classes) are coprime, so every batter sees a
    # nearly identical run distribution and fit() learns a ~0 coefficient for
    # the batter run effect.  Set it explicitly (deterministic and fast) so the
    # injected batter effect actually flows into match_effect.
    batter_col = 38 + len(model.train_seasons)
    batter_coeffs = np.array([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 0.0])
    model.stage2_coef_[:, batter_col] = batter_coeffs
    model.batter["neg_batter"] = np.array([-0.8, 0.0])

    pre_neg = prepare(_df([_ball(striker="neg_batter")]))
    pre_unk = prepare(_df([_ball(striker="unknown_batter")]))

    assert model.match_effect(pre_neg)[0][0] > model.match_effect(pre_unk)[0][0]

    variant = fit(df, seasons=[2020], variant="no_start_no_batter")
    # The variant may drop the batter block from its design matrix, so only set
    # the column when it exists.  Either way _design ignores batter_eff, so
    # injecting a batter effect must not change the variant's output.
    if batter_col < variant.coef_.shape[1]:
        variant.coef_[:, batter_col] = batter_coeffs
    variant.batter["neg_batter"] = np.array([-0.8, 0.0])
    np.testing.assert_allclose(variant.match_effect(pre_neg), variant.match_effect(pre_unk))


def test_probs_vectorised_speed_and_parity():
    model = fit(_synthetic_df(), seasons=[2020])
    rng = np.random.default_rng(42)
    n = 20000
    over = rng.integers(1, 21, n)                # overs 1..20
    balls_faced = rng.choice([-5, 0, 4, 5, 10, 20, 30, 50], n)
    rrr = rng.integers(0, 21, n).astype(float)   # rrr 0..20
    wkts = rng.integers(0, 10, n)                # wkts 0..9

    # probs() requires season, batter_eff and match_eff (each (m, 2) effects)
    model.probs(
        over[:1], balls_faced[:1], rrr[:1], wkts[:1],
        season=2020,
        batter_eff=np.zeros((1, 2), dtype=np.float64),
        match_eff=np.zeros((1, 2), dtype=np.float64),
    )  # warm-up

    batter_eff = np.zeros((n, 2), dtype=np.float64)
    match_eff = np.zeros((n, 2), dtype=np.float64)
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        batch = model.probs(
            over, balls_faced, rrr, wkts,
            season=2020, batter_eff=batter_eff, match_eff=match_eff,
        )
        times.append(time.perf_counter() - t0)
    assert min(times) < 0.05
    assert batch.shape == (n, 7)

    row_by_row = np.vstack([
        model.probs(
            over[i:i + 1], balls_faced[i:i + 1], rrr[i:i + 1], wkts[i:i + 1],
            season=2020,
            batter_eff=np.zeros((1, 2), dtype=np.float64),
            match_eff=np.zeros((1, 2), dtype=np.float64),
        )
        for i in range(200)
    ])
    np.testing.assert_allclose(batch[:200], row_by_row, atol=1e-12, rtol=0)

    empty = model.probs(
        over[:0], balls_faced[:0], rrr[:0], wkts[:0],
        season=2020,
        batter_eff=np.zeros((0, 2), dtype=np.float64),
        match_eff=np.zeros((0, 2), dtype=np.float64),
    )
    assert empty.shape == (0, 7)


def test_prepare_retired_out_and_extras():
    # "retired out" on a legal ball keeps its runs class, never the wicket class 6
    ys = [
        _one_y(_ball(is_wicket=1, wicket_type="retired out", player_out="b1",
                     runs_batter=r, runs_total=r))
        for r in [0, 1, 5, 6]
    ]
    assert ys == [0, 1, 4, 5]
    assert 6 not in ys

    # "retired out" on an illegal delivery stays unlabelled
    for illegal in (dict(wides=1), dict(noballs=1)):
        row = _ball(legal=0, is_wicket=1, wicket_type="retired out",
                    player_out="b1", **illegal)
        assert _one_y(row) == -1

    # any other dismissal (incl. NaN/None/missing wicket_type) is still class 6
    for wt in ("retired hurt", "bowled", np.nan, None):
        assert _one_y(_ball(is_wicket=1, wicket_type=wt, player_out="b1")) == 6
    no_wt_col = _df([_ball(is_wicket=1, player_out="b1")]).drop(columns=["wicket_type"])
    assert int(prepare(no_wt_col)["y"].iloc[0]) == 6

    # extras: wkt_runs only sees the normal wicket; the retired-out wide is no illegal wicket
    rows = [
        _ball(ball_seq=1, is_wicket=1, wicket_type="bowled", player_out="b1",
              runs_batter=0, runs_total=0),
        _ball(ball_seq=2, is_wicket=1, wicket_type="retired out", player_out="b1",
              runs_batter=2, runs_total=2),
        _ball(ball_seq=3, legal=0, wides=1, runs_extras=1, runs_total=1,
              is_wicket=1, wicket_type="retired out", player_out="b1"),
    ]
    extras = fit(_df(rows), seasons=[2020]).extras
    np.testing.assert_allclose(np.asarray(extras["wkt_runs"]).ravel(), [0.0])
    np.testing.assert_array_equal(np.asarray(extras["illegal"])[:, 3], 0)
