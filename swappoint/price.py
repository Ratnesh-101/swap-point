"""Study 2: parametric chase win-probability model, monotonicity gate, and wicket pricing."""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from scipy.special import expit

from . import baseline, gate

__all__ = [
    "training_rows",
    "fit",
    "predict",
    "monotone_ok",
    "fit_checked",
    "price",
    "evaluate",
    "bootstrap",
]

_TOL = 1e-12
_EPS_DZ0 = 1e-3
_EPS_R0 = 1e-4
_EPS_S0 = 1e-3
_START = np.array([15.0] + [12.0] * 9 + [1.3, 10.0, 1.5])
_ALT_START = np.array([24.0] + [16.0] * 9 + [1.0, 14.0, 0.8])
_MINIMIZE_OPTIONS: Dict[str, Any] = {
    "maxiter": 2000,
    "maxfun": 50000,
    "ftol": 1e-10,
    "gtol": 1e-6,
}


def training_rows(df: pd.DataFrame) -> pd.DataFrame:
    """First delivery of each over 6..20 per match, in delivery order, with integer 'won'."""
    last = df.drop_duplicates("match_id", keep="last")
    won_by_match = pd.Series(
        ((last["runs_needed"] - last["runs_total"]) <= 0).astype(int).to_numpy(),
        index=pd.Index(last["match_id"]),
    )
    overs = df["over"]
    first = df[(overs >= 6) & (overs <= 20)].groupby(["match_id", "over"], sort=False).head(1).copy()
    first["won"] = first["match_id"].map(won_by_match).astype(int)
    return first.reset_index(drop=True)


def _make_objective(
    a: np.ndarray,
    u: np.ndarray,
    sq_u: np.ndarray,
    w_idx: np.ndarray,
    y: np.ndarray,
    v: np.ndarray,
    fix_s1_zero: bool,
) -> Callable[[np.ndarray], Any]:
    total = float(np.sum(v))

    def objective(theta: np.ndarray) -> Any:
        z0 = np.cumsum(theta[:10])
        r0 = theta[10]
        s0 = theta[11]
        s1 = 0.0 if fix_s1_zero else theta[12]
        z = z0[w_idx]
        q = np.minimum(r0 * u / z, 1e4)
        e = np.exp(-q)
        Z = z * (-np.expm1(-q))
        sigma = s0 + s1 * sq_u
        eta = (Z - a) / sigma
        f = float(np.dot(v, np.logaddexp(0.0, eta) - y * eta)) / total
        if not np.isfinite(f):
            return np.inf, np.zeros_like(theta)
        g = v * (expit(eta) - y) / total
        dZ_dz = 1.0 - e * (1.0 + q)
        counts = np.bincount(w_idx, weights=g * dZ_dz / sigma, minlength=10)
        grad_dz = np.cumsum(counts[::-1])[::-1]
        grad_r0 = float(np.sum(g * u * e / sigma))
        grad_s0 = float(-np.sum(g * eta / sigma))
        if fix_s1_zero:
            grad = np.concatenate([grad_dz, [grad_r0, grad_s0]])
        else:
            grad_s1 = float(-np.sum(g * eta * sq_u / sigma))
            grad = np.concatenate([grad_dz, [grad_r0, grad_s0, grad_s1]])
        if not np.all(np.isfinite(grad)):
            return f, np.zeros_like(grad)
        return f, grad

    return objective


def fit(
    rows: pd.DataFrame,
    weights: Optional[ArrayLike] = None,
    *,
    fix_s1_zero: bool = False,
) -> Dict[str, Any]:
    """Weighted MLE of P(win) = logistic((Z(u, w) - runs_needed) / (s0 + s1 * sqrt(u)))."""
    a_all = rows["runs_needed"].to_numpy(dtype=float)
    u_all = np.maximum(rows["legal_balls_left"].to_numpy(dtype=float), 0.0)
    k_all = rows["wickets_lost"].to_numpy(dtype=float)
    y_all = rows["won"].to_numpy(dtype=float)
    if weights is None:
        v_all = np.ones(len(rows), dtype=float)
    else:
        v_all = np.asarray(weights, dtype=float).ravel()
    if v_all.shape[0] != len(rows):
        raise ValueError("price.fit: weights length must match number of rows")
    v_all = np.maximum(np.nan_to_num(v_all, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    mask = (
        np.isfinite(a_all)
        & np.isfinite(u_all)
        & np.isfinite(k_all)
        & (a_all > 0)
        & (k_all < 10)
        & (v_all > 0)
    )
    a = a_all[mask]
    u = u_all[mask]
    k = k_all[mask]
    y = y_all[mask]
    v = v_all[mask]
    if a.size == 0:
        raise ValueError("price.fit: no usable rows (need runs_needed > 0, wickets_lost < 10)")
    w_idx = np.clip(np.rint(10.0 - k), 1, 10).astype(np.intp) - 1
    sq_u = np.sqrt(u)
    n_par = 12 if fix_s1_zero else 13
    lb = np.array([_EPS_DZ0] + [0.0] * 9 + [_EPS_R0, _EPS_S0] + ([0.0] if not fix_s1_zero else []))
    ub = np.full(n_par, np.inf)
    bounds = list(zip(lb, ub))
    objective = _make_objective(a, u, sq_u, w_idx, y, v, fix_s1_zero)

    def run(x0: np.ndarray) -> Any:
        start = np.clip(np.asarray(x0, dtype=float)[:n_par], lb, ub)
        return minimize(
            objective, start, jac=True, method="L-BFGS-B", bounds=bounds, options=_MINIMIZE_OPTIONS
        )

    res = run(_START)
    if not res.success:
        retry = run(_ALT_START)
        if retry.success or (
            np.isfinite(retry.fun) and (not np.isfinite(res.fun) or retry.fun <= res.fun)
        ):
            res = retry
    theta = np.asarray(res.x, dtype=float)
    if not (np.isfinite(res.fun) and np.all(np.isfinite(theta))):
        raise ValueError("price.fit: optimization produced non-finite parameters")
    if not res.success:
        warnings.warn(
            "price.fit: L-BFGS-B did not converge; returning best-effort fit", RuntimeWarning
        )
    dz = theta[:10].copy()
    dz[0] = max(float(dz[0]), _EPS_DZ0)
    dz[1:] = np.maximum(dz[1:], 0.0)
    return {
        "z0": [float(x) for x in np.cumsum(dz)],
        "r0": float(max(theta[10], _EPS_R0)),
        "s0": float(max(theta[11], _EPS_S0)),
        "s1": 0.0 if fix_s1_zero else float(max(theta[12], 0.0)),
    }


def predict(
    model: Dict[str, Any],
    runs_needed: ArrayLike,
    balls_left: ArrayLike,
    wickets_lost: ArrayLike,
) -> np.ndarray:
    """Broadcast win probabilities with deterministic rules for rn <= 0 and k >= 10."""
    z0 = np.asarray(model["z0"], dtype=float)
    r0 = float(model["r0"])
    s0 = float(model["s0"])
    s1 = float(model.get("s1", 0.0))
    rn = np.asarray(runs_needed, dtype=float)
    b = np.asarray(balls_left, dtype=float)
    k = np.asarray(wickets_lost, dtype=float)
    rn, b, k = np.broadcast_arrays(rn, b, k)
    u = np.maximum(b, 0.0)
    w_idx = np.clip(np.rint(10.0 - k), 1, 10).astype(np.intp) - 1
    with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
        z = z0[w_idx]
        q = r0 * u / z
        Z = z * (-np.expm1(-q))
        sigma = s0 + s1 * np.sqrt(u)
        p = expit((Z - rn) / sigma)
    p = np.where(k >= 10, 0.0, p)
    p = np.where(rn <= 0, 1.0, p)
    return np.asarray(p, dtype=float)


def monotone_ok(model: Dict[str, Any]) -> bool:
    """True if win prob is monotone in runs_needed, balls_left, wickets_lost on the full grid."""
    runs = np.arange(1, 201, dtype=float)
    balls = np.arange(1, 121, dtype=float)
    wkts = np.arange(0, 10, dtype=float)
    gr, gb, gk = np.meshgrid(runs, balls, wkts, indexing="ij")
    p = predict(model, gr, gb, gk)
    return bool(
        np.all(p[1:] <= p[:-1] + _TOL)
        and np.all(p[:, 1:] >= p[:, :-1] - _TOL)
        and np.all(p[:, :, 1:] <= p[:, :, :-1] + _TOL)
    )


def fit_checked(rows: pd.DataFrame, weights: Optional[ArrayLike] = None) -> Dict[str, Any]:
    """Fit; refit with s1 fixed to zero when monotonicity fails."""
    model = fit(rows, weights)
    if not monotone_ok(model):
        model = fit(rows, weights, fix_s1_zero=True)
    return model


def price(
    predict_fn: Callable[..., ArrayLike],
    runs_needed: ArrayLike,
    balls_left: ArrayLike,
    wickets_lost: ArrayLike,
    max_extra: int = 200,
) -> np.ndarray:
    """Smallest x in 0..max_extra with predict_fn(rn - x, b, k + 1) >= predict_fn(rn, b, k); NaN if none or k >= 9."""
    rn = np.asarray(runs_needed, dtype=float)
    b = np.asarray(balls_left, dtype=float)
    k = np.asarray(wickets_lost, dtype=float)
    rn, b, k = np.broadcast_arrays(rn, b, k)
    flat_rn = rn.ravel()
    flat_b = b.ravel()
    flat_k = k.ravel()
    base = np.broadcast_to(
        np.asarray(predict_fn(flat_rn, flat_b, flat_k), dtype=float), flat_rn.shape
    )
    out = np.full(flat_rn.shape, np.nan)
    pending = flat_k < 9.0
    for x in range(int(max_extra) + 1):
        if not np.any(pending):
            break
        alt = np.asarray(
            predict_fn(flat_rn[pending] - float(x), flat_b[pending], flat_k[pending] + 1.0),
            dtype=float,
        )
        hit = np.zeros(flat_rn.shape, dtype=bool)
        hit[pending] = alt >= base[pending]
        out[hit] = float(x)
        pending = pending & ~hit
    return out.reshape(rn.shape)


def evaluate(df: pd.DataFrame) -> Dict[str, Any]:
    """Leave-one-season-out CV of the price model vs the linear baseline, innings-weighted."""
    rows = training_rows(df)
    seasons = sorted(pd.unique(rows["season"]).tolist())
    p_parts: List[np.ndarray] = []
    pb_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    mid_parts: List[np.ndarray] = []
    for season in seasons:
        train = rows[rows["season"] != season]
        test = rows[rows["season"] == season]
        if train.empty or test.empty:
            continue
        model = fit_checked(train, gate.innings_weights(train["match_id"].to_numpy()))
        rn = test["runs_needed"].to_numpy(dtype=float)
        bl = test["legal_balls_left"].to_numpy(dtype=float)
        wk = test["wickets_lost"].to_numpy(dtype=float)
        p_parts.append(np.asarray(predict(model, rn, bl, wk), dtype=float))
        bmodel = baseline.fit(df, sorted(pd.unique(train["season"]).tolist()))
        pb_parts.append(np.asarray(baseline.predict(bmodel, rn, bl, wk), dtype=float))
        y_parts.append(test["won"].to_numpy(dtype=float))
        mid_parts.append(test["match_id"].to_numpy())
    if not p_parts:
        raise ValueError("price.evaluate: no evaluable seasons")
    p = np.concatenate(p_parts)
    pb = np.concatenate(pb_parts)
    y = np.concatenate(y_parts)
    mid = np.concatenate(mid_parts)
    w = gate.innings_weights(mid)
    cal5 = float(gate.calibration_error(p, y, w, bins=5))
    cal10 = float(gate.calibration_error(p, y, w, bins=10))
    brier = float(gate.brier(p, y, w))
    brier_linear = float(gate.brier(pb, y, w))
    return {
        "cal5": cal5,
        "cal10": cal10,
        "brier": brier,
        "brier_linear": brier_linear,
        "pass": bool((cal5 <= 0.04) and (brier - brier_linear <= 0.005)),
    }


def bootstrap(rows: pd.DataFrame, n: int = 200, seed: int = 0) -> List[Dict[str, Any]]:
    """Resample whole matches with replacement; return n refit_checked models with multiplicity weights."""
    rng = np.random.default_rng(seed)
    match_ids = pd.unique(rows["match_id"])
    m = len(match_ids)
    if m == 0:
        raise ValueError("price.bootstrap: no matches to resample")
    codes = pd.Categorical(rows["match_id"], categories=match_ids).codes
    models: List[Dict[str, Any]] = []
    for _ in range(int(n)):
        counts = np.bincount(rng.integers(0, m, size=m), minlength=m)
        mult = counts[codes].astype(float)
        keep = mult > 0
        sub = rows.loc[keep]
        w = gate.innings_weights(sub["match_id"].to_numpy()) * mult[keep]
        models.append(fit_checked(sub, w))
    return models
