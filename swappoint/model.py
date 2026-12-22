from __future__ import annotations

import pickle
from bisect import bisect_left
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .features import RUNS, bucket_index, prepare

_RUNS = np.asarray(RUNS, dtype=np.float64)
_BUCKET_START = 20
_RRR_START = 25
_WKTS_START = 27
_SEASON_START = 38


def shrink(sum_resid: np.ndarray, n: np.ndarray | float, k: float) -> np.ndarray:
    return np.asarray(sum_resid, dtype=np.float64) / (
        np.asarray(n, dtype=np.float64) + k
    )


def season_coef_for(
    season: int, train_seasons: list[int], season_coefs: np.ndarray
) -> np.ndarray:
    seasons = sorted(int(s) for s in train_seasons)
    coefs = np.asarray(season_coefs, dtype=np.float64)
    if not seasons:
        return np.zeros(7, dtype=np.float64)

    pos = bisect_left(seasons, int(season))
    if pos < len(seasons) and seasons[pos] == int(season):
        return coefs[pos]
    if pos == 0:
        return coefs[0]
    if pos == len(seasons):
        return coefs[-1]
    return 0.5 * (coefs[pos - 1] + coefs[pos])


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    if z.shape[0] == 0:
        return np.empty((0, 7), dtype=np.float64)
    z = z - np.max(z, axis=1, keepdims=True)
    np.exp(z, out=z)
    z /= np.sum(z, axis=1, keepdims=True)
    return z


def _design(
    over: np.ndarray,
    bucket: np.ndarray,
    rrr: np.ndarray,
    wkts: np.ndarray,
    season_codes: np.ndarray,
    batter_eff: np.ndarray,
    match_eff: np.ndarray,
    n_seasons: int,
    variant: str,
) -> np.ndarray:
    n = len(over)
    batter_start = _SEASON_START + n_seasons
    match_start = batter_start + 2
    x = np.zeros((n, match_start + 2), dtype=np.float32)
    rows = np.arange(n)

    overs = np.clip(np.asarray(over, dtype=np.int64).reshape(-1), 1, 20)
    x[rows, overs - 1] = 1.0

    if variant != "no_start_no_batter":
        buckets = np.clip(np.asarray(bucket, dtype=np.int64).reshape(-1), 0, 4)
        x[rows, _BUCKET_START + buckets] = 1.0

    r = np.asarray(rrr, dtype=np.float64).reshape(-1)
    r = np.nan_to_num(r, nan=0.0, posinf=36.0, neginf=0.0)
    r = np.clip(r, 0.0, 36.0) / 36.0
    x[:, _RRR_START] = r
    x[:, _RRR_START + 1] = r * r

    wickets = np.clip(np.asarray(wkts, dtype=np.int64).reshape(-1), 0, 10)
    x[rows, _WKTS_START + wickets] = 1.0

    codes = np.asarray(season_codes, dtype=np.int64).reshape(-1)
    valid = (codes >= 0) & (codes < n_seasons)
    if np.any(valid):
        x[rows[valid], _SEASON_START + codes[valid]] = 1.0

    if variant != "no_start_no_batter":
        be = np.nan_to_num(
            np.asarray(batter_eff, dtype=np.float64).reshape(n, 2),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        x[:, batter_start : batter_start + 2] = be

    me = np.nan_to_num(
        np.asarray(match_eff, dtype=np.float64).reshape(n, 2),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    x[:, match_start : match_start + 2] = me
    return x


def _fit_logit(
    x: np.ndarray,
    y: np.ndarray,
    weight: np.ndarray,
    warm_coef: np.ndarray | None,
    warm_intercept: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    n_features = x.shape[1]
    x = np.asarray(x, dtype=np.float64)
    coef = np.zeros((7, n_features), dtype=np.float64)
    intercept = np.full(7, -30.0, dtype=np.float64)
    classes = np.unique(y)

    if len(y) == 0:
        return coef, intercept
    if len(classes) == 1:
        intercept[int(classes[0])] = 0.0
        return coef, intercept

    use_warm = (
        warm_coef is not None
        and warm_intercept is not None
        and warm_coef.shape == (7, n_features)
        and warm_intercept.shape == (7,)
    )
    clf = LogisticRegression(
        alpha=1.0,
        solver="lbfgs",
        tol=1e-4,
        max_iter=1000,
        warm_start=use_warm,
    )
    if use_warm and len(classes) == 7:
        clf.classes_ = np.arange(7)
        clf.coef_ = np.asarray(warm_coef, dtype=x.dtype).copy()
        clf.intercept_ = np.asarray(warm_intercept, dtype=x.dtype).copy()

    try:
        clf.fit(x, y, sample_weight=weight)
    except (AttributeError, TypeError, ValueError):
        if not use_warm:
            raise
        clf = LogisticRegression(
            alpha=1.0, solver="lbfgs", tol=1e-4, max_iter=1000
        )
        clf.fit(x, y, sample_weight=weight)

    fitted_classes = np.asarray(clf.classes_, dtype=np.int64)
    fitted_coef = np.asarray(clf.coef_, dtype=np.float64)
    fitted_intercept = np.asarray(clf.intercept_, dtype=np.float64)

    if len(fitted_classes) == 2 and fitted_coef.shape[0] == 1:
        intercept[fitted_classes[0]] = 0.0
        coef[fitted_classes[1]] = fitted_coef[0]
        intercept[fitted_classes[1]] = fitted_intercept[0]
    else:
        for i, cls in enumerate(fitted_classes):
            coef[cls] = fitted_coef[i]
            intercept[cls] = fitted_intercept[i]
    return coef, intercept


def _warm_params(
    warm: Model | None,
    coef_attr: str,
    intercept_attr: str,
    n_features: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if warm is None:
        return None, None
    coef = getattr(warm, coef_attr, None)
    intercept = getattr(warm, intercept_attr, None)
    if coef is None or intercept is None:
        return None, None
    coef = np.asarray(coef, dtype=np.float64)
    intercept = np.asarray(intercept, dtype=np.float64)
    if coef.shape != (7, n_features) or intercept.shape != (7,):
        return None, None
    return coef, intercept


def _batter_training_effects(
    striker: np.ndarray,
    match_id: np.ndarray,
    residual: np.ndarray,
    weight: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    n = len(weight)
    if n == 0:
        return np.empty((0, 2), dtype=np.float64), {}

    striker_codes, striker_levels = pd.factorize(striker, sort=False)
    match_codes, match_levels = pd.factorize(match_id, sort=False)
    pair_keys = striker_codes * max(len(match_levels), 1) + match_codes
    pair_codes, _ = pd.factorize(pair_keys, sort=False)

    total_n = np.bincount(
        striker_codes, weights=weight, minlength=len(striker_levels)
    )
    pair_n = np.bincount(pair_codes, weights=weight)
    total_resid = np.column_stack(
        [
            np.bincount(
                striker_codes,
                weights=weight * residual[:, j],
                minlength=len(striker_levels),
            )
            for j in range(2)
        ]
    )
    pair_resid = np.column_stack(
        [
            np.bincount(pair_codes, weights=weight * residual[:, j])
            for j in range(2)
        ]
    )

    loo_n = total_n[striker_codes] - pair_n[pair_codes]
    loo_resid = total_resid[striker_codes] - pair_resid[pair_codes]
    training_effect = loo_resid / (loo_n[:, None] + 100.0)
    full_effect = total_resid / (total_n[:, None] + 100.0)
    effects = {
        str(name): full_effect[i].copy()
        for i, name in enumerate(striker_levels)
    }
    return training_effect, effects


def _over_start_effects(
    match_id: np.ndarray,
    over: np.ndarray,
    residual: np.ndarray,
    weight: np.ndarray,
) -> np.ndarray:
    n = len(weight)
    if n == 0:
        return np.empty((0, 2), dtype=np.float64)

    match_codes, _ = pd.factorize(match_id, sort=False)
    over_keys = np.clip(np.asarray(over, dtype=np.int64), 0, 31)
    keys = match_codes * 32 + over_keys
    unique_keys, inverse = np.unique(keys, return_inverse=True)
    inverse = inverse.reshape(-1)
    n_groups = len(unique_keys)

    group_n = np.bincount(inverse, weights=weight, minlength=n_groups)
    group_resid = np.column_stack(
        [
            np.bincount(
                inverse, weights=weight * residual[:, j], minlength=n_groups
            )
            for j in range(2)
        ]
    )
    before_n = np.zeros(n_groups, dtype=np.float64)
    before_resid = np.zeros((n_groups, 2), dtype=np.float64)
    group_match = unique_keys // 32

    start = 0
    while start < n_groups:
        end = start + 1
        while end < n_groups and group_match[end] == group_match[start]:
            end += 1
        section = slice(start, end)
        cumulative_n = np.cumsum(group_n[section])
        cumulative_resid = np.cumsum(group_resid[section], axis=0)
        before_n[section] = cumulative_n - group_n[section]
        before_resid[section] = cumulative_resid - group_resid[section]
        start = end

    row_n = before_n[inverse]
    row_resid = before_resid[inverse]
    return row_resid / (row_n[:, None] + 60.0)


def _weighted_variance(residual: np.ndarray, weight: np.ndarray) -> np.ndarray:
    if len(residual) == 0:
        return np.zeros(2, dtype=np.float64)
    total_weight = float(np.sum(weight))
    mean = np.sum(weight[:, None] * residual, axis=0) / total_weight
    var = np.sum(weight[:, None] * (residual - mean) ** 2, axis=0) / total_weight
    return np.maximum(var, 0.0).astype(np.float64)


def _weighted_distribution(
    values: np.ndarray, weight: np.ndarray, fallback: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.int64)
    if len(values) == 0:
        return np.asarray(fallback, dtype=np.int64), np.ones(1, dtype=np.float64)

    if values.ndim == 1:
        unique, inverse = np.unique(values, return_inverse=True)
    else:
        unique, inverse = np.unique(values, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    totals = np.bincount(inverse, weights=weight, minlength=len(unique))
    total = float(np.sum(totals))
    if total <= 0.0:
        return np.asarray(fallback, dtype=np.int64), np.ones(1, dtype=np.float64)
    probability = np.asarray(totals / total, dtype=np.float64)
    return unique.astype(np.int64, copy=False), probability


def _extras(df: pd.DataFrame, weight: np.ndarray) -> dict:
    n = len(df)
    y = df["y"].to_numpy(dtype=np.int64)
    overs = pd.to_numeric(df["over"], errors="coerce").fillna(-1).to_numpy(
        dtype=np.int64
    )
    wides = pd.to_numeric(df["wides"], errors="coerce").fillna(0).to_numpy()
    noballs = pd.to_numeric(df["noballs"], errors="coerce").fillna(0).to_numpy()
    illegal_mask = (wides > 0) | (noballs > 0)

    valid_over = (overs >= 1) & (overs <= 20)
    over_index = overs[valid_over] - 1
    valid_weight = weight[valid_over]
    denominator = np.bincount(
        over_index, weights=valid_weight, minlength=20
    )
    illegal_valid = illegal_mask[valid_over]
    numerator = np.bincount(
        over_index[illegal_valid],
        weights=valid_weight[illegal_valid],
        minlength=20,
    )
    p_illegal = np.divide(
        numerator,
        denominator,
        out=np.zeros(20, dtype=np.float64),
        where=denominator > 0,
    )

    def integer_column(name: str) -> np.ndarray:
        return pd.to_numeric(df[name], errors="coerce").fillna(0).to_numpy(
            dtype=np.int64
        )

    runs_total = integer_column("runs_total")
    runs_batter = integer_column("runs_batter")
    faced = (noballs > 0).astype(np.int64)
    illegal_wicket = (
        pd.to_numeric(df["is_wicket"], errors="coerce").fillna(0).to_numpy() > 0
    )
    if "wicket_type" in df.columns:
        wicket_type = df["wicket_type"].astype("object").fillna("")
        retired_out = (
            wicket_type.str.strip().str.lower().eq("retired out").to_numpy(dtype=bool)
        )
        illegal_wicket &= ~retired_out
    illegal_wicket = illegal_wicket.astype(np.int64)
    illegal_values = np.column_stack(
        [runs_total, runs_batter, faced, illegal_wicket]
    )
    illegal, illegal_p = _weighted_distribution(
        illegal_values[illegal_mask],
        weight[illegal_mask],
        np.array([[0, 0, 0, 0]], dtype=np.int64),
    )

    dot_mask = y == 0
    byes = integer_column("byes")
    legbyes = integer_column("legbyes")
    dot_values = byes + legbyes
    dot_runs, dot_p = _weighted_distribution(
        dot_values[dot_mask],
        weight[dot_mask],
        np.array([0], dtype=np.int64),
    )

    class_four = y == 4
    class_four_weight = float(np.sum(weight[class_four]))
    five_mask = class_four & (runs_batter == 5)
    p_five = (
        float(np.sum(weight[five_mask]) / class_four_weight)
        if class_four_weight > 0.0
        else 0.0
    )

    wicket_mask = y == 6
    wkt_runs, wkt_p = _weighted_distribution(
        runs_total[wicket_mask],
        weight[wicket_mask],
        np.array([0], dtype=np.int64),
    )

    wicket_weight = float(np.sum(weight[wicket_mask]))
    nonstriker_out = (
        df["player_out"]
        .eq(df["non_striker"])
        .fillna(False)
        .to_numpy(dtype=bool)
    )
    p_nonstriker_out = (
        float(
            np.sum(weight[wicket_mask & nonstriker_out]) / wicket_weight
        )
        if wicket_weight > 0.0
        else 0.0
    )

    p_new_takes_strike = 1.0
    if np.any(wicket_mask):
        grouped = df.groupby("match_id", sort=False, dropna=False)
        next_striker = grouped["striker"].shift(-1)
        next_over = grouped["over"].shift(-1)
        same_over = (
            next_over.eq(df["over"]).fillna(False).to_numpy(dtype=bool)
        )
        striker_out = (
            df["player_out"]
            .astype(str)
            .eq(df["striker"].astype(str))
            .to_numpy(dtype=bool)
        )
        eligible = wicket_mask & same_over & striker_out
        eligible_weight = float(np.sum(weight[eligible]))
        if eligible_weight > 0.0:
            new_striker = (
                next_striker.notna()
                & next_striker.ne(df["striker"])
                & next_striker.ne(df["non_striker"])
            )
            new_mask = new_striker.fillna(False).to_numpy(dtype=bool)
            p_new_takes_strike = float(
                np.sum(weight[eligible & new_mask]) / eligible_weight
            )

    return {
        "p_illegal": p_illegal,
        "illegal": illegal,
        "illegal_p": illegal_p,
        "dot_runs": dot_runs,
        "dot_p": dot_p,
        "p_five": p_five,
        "wkt_runs": wkt_runs,
        "wkt_p": wkt_p,
        "p_nonstriker_out": p_nonstriker_out,
        "p_new_takes_strike": p_new_takes_strike,
    }


class Model:
    def __init__(self) -> None:
        self.train_seasons: list[int] = []
        self.stage1_coef_ = np.zeros((7, 42), dtype=np.float64)
        self.stage1_intercept_ = np.zeros(7, dtype=np.float64)
        self.stage2_coef_ = np.zeros((7, 42), dtype=np.float64)
        self.stage2_intercept_ = np.zeros(7, dtype=np.float64)
        self.stage2_season_coefs = np.empty((0, 7), dtype=np.float64)
        self.coef_ = np.zeros((7, 42), dtype=np.float64)
        self.intercept_ = np.zeros(7, dtype=np.float64)
        self.season_coefs = np.empty((0, 7), dtype=np.float64)
        self.variant = "full"
        self.batter: dict[str, np.ndarray] = {}
        self.var_resid = np.zeros(2, dtype=np.float64)
        self.extras: dict = {}

    def _stage_probs(
        self,
        coef: np.ndarray,
        intercept: np.ndarray,
        season_coefs: np.ndarray,
        over: np.ndarray,
        balls_faced: np.ndarray,
        rrr: np.ndarray,
        wkts: np.ndarray,
        season: int,
        batter_eff: np.ndarray,
        match_eff: np.ndarray,
    ) -> np.ndarray:
        over = np.asarray(over, dtype=np.int64).reshape(-1)
        n = len(over)
        faced = np.asarray(balls_faced).reshape(-1)
        bucket = np.asarray(bucket_index(faced), dtype=np.int64).reshape(-1)
        x = _design(
            over,
            bucket,
            np.asarray(rrr).reshape(-1),
            np.asarray(wkts).reshape(-1),
            np.full(n, -1, dtype=np.int64),
            batter_eff,
            match_eff,
            len(self.train_seasons),
            self.variant,
        )
        logits = x @ coef.T + intercept
        if len(self.train_seasons):
            logits += season_coef_for(
                int(season), self.train_seasons, season_coefs
            )[None, :]
        return _softmax(logits)

    def probs(
        self,
        over: np.ndarray,
        balls_faced: np.ndarray,
        rrr: np.ndarray,
        wkts: np.ndarray,
        season: int,
        batter_eff: np.ndarray,
        match_eff: np.ndarray,
    ) -> np.ndarray:
        return self._stage_probs(
            self.coef_,
            self.intercept_,
            self.season_coefs,
            over,
            balls_faced,
            rrr,
            wkts,
            season,
            batter_eff,
            match_eff,
        )

    def batter_effect(self, names: list[str]) -> np.ndarray:
        result = np.zeros((len(names), 2), dtype=np.float64)
        for i, name in enumerate(names):
            effect = self.batter.get(str(name))
            if effect is not None:
                result[i] = effect
        return result

    def match_effect(
        self, pre_df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        variance = np.maximum(
            np.asarray(self.var_resid, dtype=np.float64).reshape(2), 0.0
        )
        if pre_df.empty:
            return np.zeros(2, dtype=np.float64), np.sqrt(variance / 60.0)

        df = prepare(pre_df)
        df = df.loc[df["y"].to_numpy() >= 0]
        n = len(df)
        if n == 0:
            return np.zeros(2, dtype=np.float64), np.sqrt(variance / 60.0)

        zeros = np.zeros((n, 2), dtype=np.float64)
        if self.variant == "no_start_no_batter":
            batter_eff = zeros
        else:
            batter_eff = self.batter_effect(df["striker"])
        probabilities = self._stage_probs(
            self.stage2_coef_,
            self.stage2_intercept_,
            self.stage2_season_coefs,
            df["over"].to_numpy(dtype=np.int64),
            df["batter_balls"].to_numpy(dtype=np.int64),
            df["rrr"].to_numpy(dtype=np.float64),
            df["wickets_lost"].to_numpy(dtype=np.int64),
            int(df["season"].iloc[0]),
            batter_eff,
            zeros,
        )
        y = df["y"].to_numpy(dtype=np.int64)
        actual = np.column_stack([_RUNS[y], (y == 6).astype(np.float64)])
        expected = np.column_stack(
            [probabilities @ _RUNS, probabilities[:, 6]]
        )
        sum_resid = np.sum(actual - expected, axis=0)
        mean = shrink(sum_resid, float(n), 60.0)
        sd = np.sqrt(variance / (float(n) + 60.0))
        return mean, sd


def fit(
    df: pd.DataFrame,
    seasons: list[int],
    match_weights: dict[str, float] | None = None,
    variant: str = "full",
    warm: Model | None = None,
) -> Model:
    selected = df.loc[df["season"].isin(seasons)].copy()
    train_seasons = sorted({int(season) for season in seasons})

    if match_weights is None:
        row_weight = np.ones(len(selected), dtype=np.float64)
    else:
        weights = {
            str(key): float(value) for key, value in match_weights.items()
        }
        match_ids = selected["match_id"].astype(str)
        missing = sorted(set(match_ids.unique()) - set(weights))
        if missing:
            raise ValueError(
                "match_weights missing entries for training matches: "
                f"{missing[:10]}"
            )
        row_weight = match_ids.map(weights).to_numpy(dtype=np.float64)
    keep = row_weight > 0
    selected = selected.loc[keep].copy()
    selected["_sample_weight"] = row_weight[keep]

    prepared = prepare(selected)
    all_weight = prepared["_sample_weight"].to_numpy(dtype=np.float64)
    legal = prepared.loc[prepared["y"].to_numpy() >= 0]

    y = legal["y"].to_numpy(dtype=np.int64)
    weight = legal["_sample_weight"].to_numpy(dtype=np.float64)
    n = len(legal)
    over = legal["over"].to_numpy(dtype=np.int64)
    season_codes = pd.Categorical(
        legal["season"], categories=train_seasons
    ).codes.astype(np.int64)
    zeros = np.zeros((n, 2), dtype=np.float64)

    x = _design(
        over,
        legal["bucket"].to_numpy(dtype=np.int64),
        legal["rrr"].to_numpy(dtype=np.float64),
        legal["wickets_lost"].to_numpy(dtype=np.int64),
        season_codes,
        zeros,
        zeros,
        len(train_seasons),
        variant,
    )

    n_features = x.shape[1]
    warm1_coef, warm1_intercept = _warm_params(
        warm, "stage1_coef_", "stage1_intercept_", n_features
    )
    warm2_coef, warm2_intercept = _warm_params(
        warm, "stage2_coef_", "stage2_intercept_", n_features
    )
    warm3_coef, warm3_intercept = _warm_params(
        warm, "coef_", "intercept_", n_features
    )

    coef1, intercept1 = _fit_logit(x, y, weight, warm1_coef, warm1_intercept)
    p1 = _softmax(x @ coef1.T + intercept1)
    actual_runs = _RUNS[y]
    actual_wicket = (y == 6).astype(np.float64)
    r1 = np.column_stack(
        [actual_runs - p1 @ _RUNS, actual_wicket - p1[:, 6]]
    )

    striker = legal["striker"].astype(str).to_numpy()
    match_id = legal["match_id"].astype(str).to_numpy()
    batter_train, batter_full = _batter_training_effects(
        striker, match_id, r1, weight
    )

    batter_start = _SEASON_START + len(train_seasons)
    match_start = batter_start + 2
    if variant != "no_start_no_batter":
        x[:, batter_start : batter_start + 2] = batter_train

    coef2, intercept2 = _fit_logit(x, y, weight, warm2_coef, warm2_intercept)
    p2 = _softmax(x @ coef2.T + intercept2)
    r2 = np.column_stack(
        [actual_runs - p2 @ _RUNS, actual_wicket - p2[:, 6]]
    )
    var_resid = _weighted_variance(r2, weight)
    match_train = _over_start_effects(match_id, over, r2, weight)
    x[:, match_start : match_start + 2] = match_train

    final_coef, final_intercept = _fit_logit(
        x, y, weight, warm3_coef, warm3_intercept
    )

    n_seasons = len(train_seasons)
    model = Model()
    model.train_seasons = train_seasons
    model.stage1_coef_ = coef1
    model.stage1_intercept_ = intercept1
    model.stage2_coef_ = coef2
    model.stage2_intercept_ = intercept2
    model.stage2_season_coefs = coef2[
        :, _SEASON_START : _SEASON_START + n_seasons
    ].T.copy()
    model.coef_ = final_coef
    model.intercept_ = final_intercept
    model.season_coefs = final_coef[
        :, _SEASON_START : _SEASON_START + n_seasons
    ].T.copy()
    model.variant = variant
    model.batter = batter_full
    model.var_resid = var_resid
    model.extras = _extras(prepared, all_weight)
    return model


def save(m: Model, path: str | Path) -> None:
    with Path(path).open("wb") as file:
        pickle.dump(m, file, protocol=pickle.HIGHEST_PROTOCOL)


def load(path: str | Path) -> Model:
    with Path(path).open("rb") as file:
        return pickle.load(file)
