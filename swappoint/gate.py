"""Swap-point evaluation gates (SP2c).

Gate A: innings-weighted Brier skill vs. baseline plus calibration checks,
overall and on the post-2023 slice (with a bootstrap SE for cal5). Per
PREREGISTRATION.md, all seasons pooled decide; 2023 onwards is reported with
its noise level and has no separate pass mark.
Gate B: real per-match flag rate versus pooled null flag rates restricted
to true-nonpositive innings.
"""

import numpy as np
import pandas as pd


def innings_weights(match_id: pd.Series | np.ndarray | list) -> np.ndarray:
    """Per-row weight 1.0 / (number of rows sharing that row's match_id)."""
    ids = np.asarray(match_id)
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    return 1.0 / counts[inverse]


def brier(p, y, w=None) -> float:
    """Weighted mean of (p - y) ** 2; equal weights when w is None."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    if w is not None:
        w = np.asarray(w, dtype=float)
    return float(np.average((p - y) ** 2, weights=w))


def calibration_error(p, y, w=None, bins: int = 5) -> float:
    """Weighted calibration error over equal-weight-mass bins of p (tie-safe)."""
    p = np.asarray(p, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    if p.shape[0] != y.shape[0]:
        raise ValueError("p and y must have the same length")
    n = p.shape[0]
    if n == 0:
        return 0.0

    w = np.ones(n, dtype=float) if w is None else np.asarray(w, dtype=float).reshape(-1)
    if w.shape[0] != n:
        raise ValueError("w must have the same length as p")

    bins = int(bins)
    if bins < 1:
        raise ValueError("bins must be a positive integer")

    total = float(np.sum(w))
    if total <= 0.0:
        return 0.0

    order = np.argsort(p, kind="mergesort")
    p_s, y_s, w_s = p[order], y[order], w[order]
    cum_w = np.cumsum(w_s)

    prev_cum_w = np.concatenate(([0.0], cum_w[:-1]))
    new_group = np.concatenate(([True], p_s[1:] != p_s[:-1]))
    group_id = np.cumsum(new_group) - 1
    starts = np.flatnonzero(new_group)
    ends = np.concatenate((starts[1:], [n])) - 1
    group_start_cum_w = prev_cum_w[starts]
    group_end_cum_w = cum_w[ends]
    mid_w = (group_start_cum_w + group_end_cum_w) / 2.0
    group_bins = np.clip(np.floor(bins * mid_w / total), 0, bins - 1)
    bin_idx = group_bins.astype(np.int64)[group_id]

    boundaries = np.flatnonzero(np.diff(bin_idx)) + 1
    run_starts = np.concatenate(([0], boundaries))
    run_ends = np.concatenate((boundaries, [n]))

    err = 0.0
    for lo, hi in zip(run_starts, run_ends):
        w_run = float(np.sum(w_s[lo:hi]))
        if w_run <= 0.0:
            continue
        if p_s[hi - 1] == p_s[lo]:
            mean_p = float(p_s[lo])
        else:
            mean_p = float(np.sum(w_s[lo:hi] * p_s[lo:hi])) / w_run
        mean_y = float(np.sum(w_s[lo:hi] * y_s[lo:hi])) / w_run
        err += (w_run / total) * abs(mean_p - mean_y)
    return float(err)


def gate_a(df: pd.DataFrame) -> dict:
    """Gate A over the full sample with the post-2023 sub-analysis attached."""
    w = innings_weights(df['match_id'])
    result = _gate_metrics(
        df['p_model'].to_numpy(dtype=float),
        df['p_base'].to_numpy(dtype=float),
        df['won'].to_numpy(dtype=float),
        w,
    )
    result['post2023'] = _gate_a_post2023(df)
    return result


def _gate_metrics(
    p_model: np.ndarray, p_base: np.ndarray, won: np.ndarray, w: np.ndarray
) -> dict:
    """Brier skill vs. baseline and calibration metrics plus the pass flag."""
    brier_model = brier(p_model, won, w)
    brier_base = brier(p_base, won, w)
    cal5 = calibration_error(p_model, won, w, bins=5)
    cal10 = calibration_error(p_model, won, w, bins=10)
    return {
        'brier_model': brier_model,
        'brier_base': brier_base,
        'cal5': cal5,
        'cal10': cal10,
        'pass': bool((brier_model - brier_base <= 0.005) and (cal5 <= 0.04)),
    }


def _gate_a_post2023(df: pd.DataFrame) -> dict | None:
    """Gate A restricted to season >= 2023, plus bootstrap SE of cal5.

    Per PREREGISTRATION.md, this slice is reported with its noise level and
    has no separate pass mark, so no 'pass' key is returned here.
    """
    sub = df[df['season'] >= 2023]
    if sub.empty:
        return None
    p_model = sub['p_model'].to_numpy(dtype=float)
    p_base = sub['p_base'].to_numpy(dtype=float)
    won = sub['won'].to_numpy(dtype=float)
    w = innings_weights(sub['match_id'])
    return {
        'brier_model': brier(p_model, won, w),
        'brier_base': brier(p_base, won, w),
        'cal5': calibration_error(p_model, won, w, bins=5),
        'cal10': calibration_error(p_model, won, w, bins=10),
        'cal5_se': _bootstrap_cal5_se(sub),
    }


def _bootstrap_cal5_se(sub: pd.DataFrame, n_boot: int = 1000) -> float:
    """SE of cal5 over 1000 match-level bootstrap resamples (rng seed 0)."""
    ids = sub['match_id'].to_numpy()
    p_model = sub['p_model'].to_numpy(dtype=float)
    won = sub['won'].to_numpy(dtype=float)
    w = innings_weights(ids)
    uniq, inverse = np.unique(ids, return_inverse=True)
    rows_of = [np.flatnonzero(inverse == u) for u in range(uniq.size)]

    rng = np.random.default_rng(0)
    draws = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        picks = rng.integers(0, uniq.size, size=uniq.size)
        rows = np.concatenate([rows_of[j] for j in picks])
        draws[i] = calibration_error(p_model[rows], won[rows], w[rows], bins=5)
    return float(np.std(draws))


def flags(df: pd.DataFrame) -> pd.Series:
    """Per match_id: True iff any decision point has gain >= 0.02 and p5 > 0."""
    flagged = (df['gain'] >= 0.02) & (df['p5'] > 0)  # NaN comparisons are False
    return flagged.groupby(df['match_id']).any()


def flags_first(df: pd.DataFrame) -> pd.Series:
    """Per match_id: True iff the first decision point (minimum over) is flagged."""
    flagged = (df['gain'] >= 0.02) & (df['p5'] > 0)  # NaN comparisons are False
    at_min_over = df['over'] == df.groupby('match_id')['over'].transform('min')
    return (flagged & at_min_over).groupby(df['match_id']).any()


def gate_b(real: pd.Series, nulls: list[tuple[pd.Series, pd.Series]]) -> dict:
    """Compare the real per-match flag rate against pooled null flag rates."""
    if len(real) == 0:
        raise ValueError('empty real flags series')
    rate = float(real.mean())

    total_nonpos = 0
    flagged_nonpos = 0
    total_flagged = 0
    for f, tnp in nulls:
        total_nonpos += int(tnp.sum())
        flagged_nonpos += int((f & tnp).sum())
        total_flagged += int(f.sum())
    if total_nonpos == 0:
        raise ValueError('empty true_nonpos set')

    null_rate = flagged_nonpos / total_nonpos
    false_claim_share = flagged_nonpos / total_flagged if total_flagged else 0.0
    return {
        'rate': rate,
        'null_rate': float(null_rate),
        'informative': bool(null_rate > 0),
        'false_claim_share': float(false_claim_share),
        'pass': bool((rate >= 0.05) and (rate >= 2.0 * null_rate)),
    }
