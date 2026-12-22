"""Reusable test stubs for Swap Point: fake models, contexts, and point states."""
from collections.abc import Callable, Mapping, Sequence

import numpy as np

# Outcome classes 0..6 = runs 0, 1, 2, 3, 4, 6, wicket.
_DOT, _ONE, _SIX, _WKT = 0, 1, 5, 6

__all__ = [
    "StubModel",
    "make_ctx",
    "make_point",
    "always_six_model",
    "dot_or_one_model",
    "wicket_or_six_model",
    "role_based_model",
    "placebo_model",
]


def _default_extras() -> dict:
    return {
        "p_illegal": np.zeros(20, dtype=float),
        "illegal": np.array([[1, 0, 0, 0]], dtype=np.int64),
        "illegal_p": np.array([1.0], dtype=float),
        "dot_runs": np.array([0], dtype=np.int64),
        "dot_p": np.array([1.0], dtype=float),
        "p_five": 0.0,
        "wkt_runs": np.array([0], dtype=np.int64),
        "wkt_p": np.array([1.0], dtype=float),
        "p_nonstriker_out": 0.0,
        "p_new_takes_strike": 1.0,
    }


_INT_EXTRAS = frozenset({"illegal", "dot_runs", "wkt_runs"})
_FLOAT_EXTRAS = frozenset({"p_illegal", "illegal_p", "dot_p", "wkt_p"})


def _build_extras(overrides: dict | None) -> dict:
    extras = _default_extras()
    if overrides:
        for key, value in overrides.items():
            if key in _INT_EXTRAS:
                extras[key] = np.asarray(value, dtype=np.int64)
            elif key in _FLOAT_EXTRAS:
                extras[key] = np.asarray(value, dtype=float)
            else:
                extras[key] = value
    return extras


class _ProbsFn:
    """Adapts a fixed 7-vector or raw callable to the (n, 7) protocol."""

    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, over, balls_faced, rrr, wkts, season, batter_eff, match_eff):
        over = np.atleast_1d(np.asarray(over))
        n = int(over.shape[0])
        if callable(self.cfg):
            out = np.asarray(
                self.cfg(
                    over,
                    np.asarray(balls_faced),
                    np.asarray(rrr, dtype=float),
                    np.asarray(wkts),
                    season,
                    np.asarray(batter_eff, dtype=float),
                    np.asarray(match_eff, dtype=float),
                ),
                dtype=float,
            )
            if out.ndim == 1:
                out = np.tile(out.reshape(7), (n, 1))
        else:
            out = np.tile(np.asarray(self.cfg, dtype=float).reshape(7), (n, 1))
        out = np.array(out, dtype=np.float64).reshape(n, 7)
        totals = out.sum(axis=1, keepdims=True)
        nz = totals[:, 0] > 0
        if nz.any():
            out[nz] /= totals[nz]
        return out


class StubModel:
    """Configurable stand-in implementing the Swap Point model protocol."""

    def __init__(
        self,
        probs: Callable | Sequence | np.ndarray | None = None,
        extras: dict | None = None,
        batter_eff_map: Callable | Mapping | Sequence | np.ndarray = (0.0, 0.0),
        match_sd: Sequence[float] = (0.0, 0.0),
        match_mean: Sequence[float] = (0.0, 0.0),
    ) -> None:
        self._probs_cfg = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] if probs is None else probs
        self.extras = _build_extras(extras)
        self.batter_eff_map = batter_eff_map
        self.match_sd = np.asarray(match_sd, dtype=float).reshape(2)
        self.match_mean = np.asarray(match_mean, dtype=float).reshape(2)

    @property
    def probs(self) -> _ProbsFn:
        return _ProbsFn(self._probs_cfg)

    @probs.setter
    def probs(self, cfg) -> None:
        self._probs_cfg = cfg

    def batter_effect(self, names: Sequence[str]) -> np.ndarray:
        names = list(names)
        mapping = self.batter_eff_map
        if callable(mapping):
            out = np.asarray(mapping(names), dtype=float).reshape(len(names), 2)
        elif isinstance(mapping, Mapping):
            zero = np.zeros(2, dtype=float)
            rows = [np.asarray(mapping.get(nm, zero), dtype=float).reshape(2) for nm in names]
            out = np.array(rows, dtype=float).reshape(len(names), 2)
        else:
            out = np.tile(np.asarray(mapping, dtype=float).reshape(2), (len(names), 1))
        return out

    def match_effect(self, pre_df) -> tuple[np.ndarray, np.ndarray]:
        if pre_df is None or len(pre_df) == 0:
            return np.zeros(2, dtype=float), self.match_sd.copy()
        return self.match_mean.copy(), self.match_sd.copy()


def make_ctx(
    players: Sequence[str],
    batter_eff: Mapping | Sequence | np.ndarray | None = None,
    order: Sequence[int] | np.ndarray | None = None,
    match_mean: Sequence[float] = (0.0, 0.0),
    match_sd: Sequence[float] = (0.0, 0.0),
) -> dict:
    players = list(players)
    p = len(players)
    if batter_eff is None:
        eff = np.zeros((p, 2), dtype=float)
    elif isinstance(batter_eff, Mapping):
        eff = np.array(
            [np.asarray(batter_eff.get(nm, (0.0, 0.0)), dtype=float).reshape(2) for nm in players],
            dtype=float,
        ).reshape(p, 2)
    else:
        arr = np.asarray(batter_eff, dtype=float)
        eff = np.tile(arr.reshape(2), (p, 1)) if arr.ndim == 1 else arr.reshape(p, 2)
    order_arr = (
        np.arange(p, dtype=np.int64) if order is None else np.asarray(order, dtype=np.int64)
    )
    return {
        "players": players,
        "batter_eff": eff,
        "order": order_arr,
        "replacement": int(order_arr[0]) if order_arr.size > 0 else -1,
        "match_mean": np.asarray(match_mean, dtype=float).reshape(2),
        "match_sd": np.asarray(match_sd, dtype=float).reshape(2),
    }


def make_point(
    match_id: str = "m1",
    season: int = 2022,
    over: int = 19,
    runs_needed: int = 12,
    balls_left: int = 12,
    wkts: int = 2,
    striker: int = 0,
    non_striker: int = 1,
    slow_slot: int = 0,
    p_runs: Sequence | np.ndarray | None = None,
    p_balls: Sequence | np.ndarray | None = None,
) -> dict:
    if p_runs is None:
        p_runs = np.zeros(2, dtype=np.int32)
    if p_balls is None:
        p_balls = np.zeros(2, dtype=np.int32)
    return {
        "match_id": match_id,
        "season": int(season),
        "over": int(over),
        "runs_needed": int(runs_needed),
        "balls_left": int(balls_left),
        "wkts": int(wkts),
        "striker": int(striker),
        "non_striker": int(non_striker),
        "slow_slot": int(slow_slot),
        "p_runs": np.asarray(p_runs, dtype=np.int32),
        "p_balls": np.asarray(p_balls, dtype=np.int32),
    }


def _onehot(idx: int, value: float = 1.0) -> np.ndarray:
    out = np.zeros(7, dtype=float)
    out[idx] = value
    return out


def always_six_model() -> StubModel:
    return StubModel(probs=_onehot(_SIX))


def dot_or_one_model(p_one: float = 0.5) -> StubModel:
    probs = _onehot(_DOT, 1.0 - float(p_one))
    probs[_ONE] = float(p_one)
    return StubModel(probs=probs)


def wicket_or_six_model(p_wkt: float = 0.2) -> StubModel:
    probs = _onehot(_SIX, 1.0 - float(p_wkt))
    probs[_WKT] = float(p_wkt)
    return StubModel(probs=probs)


def role_based_model() -> StubModel:
    # Power hitters (batter_eff[:, 0] > 0.5) always hit six; everyone else blocks.
    def fn(over, balls_faced, rrr, wkts, season, batter_eff, match_eff):
        eff = np.asarray(batter_eff, dtype=float)
        out = np.zeros((eff.shape[0], 7), dtype=float)
        power = eff[:, 0] > 0.5
        out[power, _SIX] = 1.0
        out[~power, _DOT] = 1.0
        return out

    return StubModel(probs=fn)


def placebo_model() -> StubModel:
    # Same probabilities for every batter, never a wicket.
    return StubModel(probs=[0.4, 0.3, 0.1, 0.02, 0.13, 0.05, 0.0])
