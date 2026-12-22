from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from . import simulate


def _base_seed(seed):
    if isinstance(seed, (int, np.integer)):
        return (int(seed),)
    return tuple(int(s) for s in seed)


def eligible_slot(state) -> np.ndarray:
    striker = np.asarray(state['striker'])
    non_striker = np.asarray(state['non_striker'])
    n = striker.shape[0]
    rows = np.arange(n)
    r0 = state['p_runs'][rows, striker].astype(np.int64)
    b0 = state['p_balls'][rows, striker].astype(np.int64)
    r1 = state['p_runs'][rows, non_striker].astype(np.int64)
    b1 = state['p_balls'][rows, non_striker].astype(np.int64)
    wkts_ok = np.asarray(state['wkts']) <= 8
    e0 = wkts_ok & (b0 >= 10) & (100 * r0 < 120 * b0)
    e1 = wkts_ok & (b1 >= 10) & (100 * r1 < 120 * b1)
    both = e0 & e1
    sr = r0 * b1 - r1 * b0
    slot = np.full(n, -1, dtype=np.int32)
    pick0 = (e0 & ~e1) | (both & ((sr < 0) | ((sr == 0) & (b0 >= b1))))
    pick1 = (e1 & ~e0) | (both & ((sr > 0) | ((sr == 0) & (b0 < b1))))
    slot[pick0] = 0
    slot[pick1] = 1
    return slot


def _features(ctx, state, match_eff, mask) -> np.ndarray:
    rows = np.nonzero(mask)[0]
    striker = np.asarray(state['striker'])[rows]
    non_striker = np.asarray(state['non_striker'])[rows]
    r0 = state['p_runs'][rows, striker].astype(np.float64)
    b0 = state['p_balls'][rows, striker].astype(np.float64)
    r1 = state['p_runs'][rows, non_striker].astype(np.float64)
    b1 = state['p_balls'][rows, non_striker].astype(np.float64)
    eff0 = np.asarray(ctx['batter_eff'])[striker]
    eff1 = np.asarray(ctx['batter_eff'])[non_striker]
    inc_eff = np.asarray(ctx['batter_eff'])[
        np.asarray(ctx['order'])[np.asarray(state['next_ptr'])[rows]]
    ]
    rn = np.asarray(state['runs_needed'])[rows].astype(np.float64)
    bl = np.asarray(state['balls_left'])[rows].astype(np.float64)
    wkts = np.asarray(state['wkts'])[rows].astype(np.float64)
    rrr = np.minimum(36.0, 6.0 * rn / np.maximum(bl, 1.0))
    me = np.asarray(match_eff, dtype=np.float64)[rows]
    return np.column_stack([
        rn, bl, wkts, rrr,
        r0, b0, eff0[:, 0], eff0[:, 1],
        r1, b1, eff1[:, 0], eff1[:, 1],
        inc_eff[:, 0], inc_eff[:, 1],
        me[:, 0], me[:, 1],
    ])


class Policy:
    def __init__(self) -> None:
        self.models: dict[int, HistGradientBoostingRegressor | None] = {}
        self.constant_action: dict[int, bool] = {}

    def decide(self, ctx, point, state, match_eff) -> np.ndarray:
        n = np.asarray(state['striker']).shape[0]
        out = np.zeros(n, dtype=bool)
        bl = np.asarray(state['balls_left']).astype(np.int64)
        over = np.clip(20 - (bl - 1) // 6, 1, 20)
        slot = eligible_slot(state)
        valid = (
            (slot >= 0)
            & (np.asarray(state['wkts']) <= 8)
            & (np.asarray(state['runs_needed']) > 0)
            & (np.asarray(state['balls_left']) > 0)
            & (np.asarray(state['next_ptr']) < len(ctx['order']))
        )
        if not valid.any():
            return out
        for ov in np.unique(over[valid]):
            o = int(ov)
            mask = valid & (over == ov)
            model = self.models.get(o)
            if model is not None:
                out[mask] = model.predict(_features(ctx, state, match_eff, mask)) > 0
            elif o in self.constant_action:
                out[mask] = bool(self.constant_action[o])
        return out


def fit_policy(m, items, seed, n_pilot: int, max_items: int = 1000) -> Policy:
    pol = Policy()
    base = _base_seed(seed)
    if max_items is not None:
        max_items = int(max_items)
        if max_items <= 0:
            items = []
        elif len(items) > max_items:
            # seeded subsample (phase tag 0)
            rng_sub = np.random.default_rng(_base_seed(seed) + (0,))
            idx = np.sort(rng_sub.choice(len(items), size=max_items, replace=False))
            items = [items[int(i)] for i in idx]
    for over in range(20, 11, -1):
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for idx, (ctx, point) in enumerate(items):
            if int(point['over']) > over:
                continue
            # integer-only seed tuple: base + (phase, over, item_idx) + purpose tag
            st = base + (1, over, idx)
            n = int(n_pilot)
            p_bl = int(point['balls_left'])
            state = simulate.init_state(point, n)
            u = simulate.uniforms(st + (0,), n, p_bl)
            match_eff = simulate.match_draws(st + (1,), ctx, n)
            rng = np.random.default_rng(st + (2,))
            q = len(ctx['order'])
            # advance through real over chunks of p_bl until the target over boundary
            pos = 0
            while pos < p_bl:
                rem = p_bl - pos
                cur_over = int(np.clip(20 - (rem - 1) // 6, 1, 20))
                if cur_over >= over:
                    break
                count = rem % 6 or min(6, rem)
                slot = eligible_slot(state)
                msk = (
                    (rng.random(n) < 0.5)
                    & (slot >= 0)
                    & (np.asarray(state['next_ptr']) < q)
                    & (np.asarray(state['runs_needed']) > 0)
                    & (np.asarray(state['balls_left']) > 0)
                )
                if msk.any():
                    state = simulate.swap(state, ctx, msk, slot)
                state = simulate.play_over(
                    m, ctx, point, state, u[:, pos:pos + count], match_eff
                )
                pos += count
            if pos >= p_bl:
                continue
            rem = p_bl - pos
            cur_over = int(np.clip(20 - (rem - 1) // 6, 1, 20))
            if cur_over != over:
                continue
            slot = eligible_slot(state)
            live = (
                (slot >= 0)
                & (np.asarray(state['next_ptr']) < q)
                & (np.asarray(state['runs_needed']) > 0)
                & (np.asarray(state['balls_left']) > 0)
            )
            if not live.any():
                continue
            swapped = simulate.swap(state, ctx, live, slot)
            kept = state
            arm_pos = pos
            while arm_pos < p_bl:
                rem = p_bl - arm_pos
                count = rem % 6 or min(6, rem)
                if arm_pos > pos:
                    d = pol.decide(ctx, point, swapped, match_eff)
                    sl = eligible_slot(swapped)
                    msk = d & (sl >= 0)
                    if msk.any():
                        swapped = simulate.swap(swapped, ctx, msk, sl)
                    d = pol.decide(ctx, point, kept, match_eff)
                    sl = eligible_slot(kept)
                    msk = d & (sl >= 0)
                    if msk.any():
                        kept = simulate.swap(kept, ctx, msk, sl)
                # both arms share the same uo slice and match_eff (common random numbers)
                uo = u[:, arm_pos:arm_pos + count]
                swapped = simulate.play_over(m, ctx, point, swapped, uo, match_eff)
                kept = simulate.play_over(m, ctx, point, kept, uo, match_eff)
                arm_pos += count
            y = (
                np.asarray(simulate.outcome(swapped), dtype=np.float64)
                - np.asarray(simulate.outcome(kept), dtype=np.float64)
            )[live]
            xs.append(_features(ctx, state, match_eff, live))
            ys.append(y)
        if not ys:
            pol.models[over] = None
            continue
        X = np.concatenate(xs, axis=0)
        y = np.concatenate(ys, axis=0)
        nrows = int(X.shape[0])
        if np.unique(y).size < 2:
            pol.models[over] = None
            pol.constant_action[over] = bool(y[0] > 0)
            continue
        model = HistGradientBoostingRegressor(
            max_depth=3, min_samples_leaf=max(2, min(20, nrows // 5)), random_state=0
        )
        model.fit(X, y)
        pol.models[over] = model
    return pol


def values(m, pol, ctx, point, n_sims, seed) -> dict:
    n = int(n_sims)
    p_bl = int(point['balls_left'])
    u = simulate.uniforms(seed, n, p_bl)
    if isinstance(seed, (int, np.integer)):
        mseed = (int(seed), 999)
    else:
        mseed = tuple(int(s) for s in seed) + (999,)
    match_eff = simulate.match_draws(mseed, ctx, n)
    s0 = simulate.init_state(point, n)
    s_swap = simulate.swap(
        s0, ctx, np.ones(n, dtype=bool), np.full(n, point['slow_slot'], dtype=np.int32)
    )
    s_keep = s0
    s_never = s0
    s_first = s0
    first_done = np.zeros(n, dtype=bool)
    pos = 0
    while pos < p_bl:
        rem = p_bl - pos
        count = rem % 6 or min(6, rem)
        if pos > 0:
            if pol is not None:
                d = pol.decide(ctx, point, s_swap, match_eff)
                sl = eligible_slot(s_swap)
                msk = d & (sl >= 0)
                if msk.any():
                    s_swap = simulate.swap(s_swap, ctx, msk, sl)
                d = pol.decide(ctx, point, s_keep, match_eff)
                sl = eligible_slot(s_keep)
                msk = d & (sl >= 0)
                if msk.any():
                    s_keep = simulate.swap(s_keep, ctx, msk, sl)
            sl = eligible_slot(s_first)
            msk = (sl >= 0) & ~first_done
            if msk.any():
                s_first = simulate.swap(s_first, ctx, msk, sl)
                first_done |= msk
        uo = u[:, pos:pos + count]
        s_swap = simulate.play_over(m, ctx, point, s_swap, uo, match_eff)
        s_keep = simulate.play_over(m, ctx, point, s_keep, uo, match_eff)
        s_never = simulate.play_over(m, ctx, point, s_never, uo, match_eff)
        s_first = simulate.play_over(m, ctx, point, s_first, uo, match_eff)
        pos += count
    o_swap = np.asarray(simulate.outcome(s_swap), dtype=np.float64)
    o_keep = np.asarray(simulate.outcome(s_keep), dtype=np.float64)
    o_never = np.asarray(simulate.outcome(s_never), dtype=np.float64)
    o_first = np.asarray(simulate.outcome(s_first), dtype=np.float64)
    p_swap = float(np.mean(o_swap))
    p_keep = float(np.mean(o_keep))
    p_never = float(np.mean(o_never))
    se = float(np.std(o_swap - o_keep, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return {
        'p_swap': p_swap,
        'p_keep': p_keep,
        'p_never': p_never,
        'gain': p_swap - p_keep,
        'gain_never': p_swap - p_never,
        'se': se,
        'keep_minus_never': p_keep - p_never,
        'lift_over_first': p_keep - float(np.mean(o_first)),
    }
