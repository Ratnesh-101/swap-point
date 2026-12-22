from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import build

RUNS = (0, 1, 2, 3, 4, 6, 0)
_RUNS = np.asarray(RUNS, dtype=np.int32)


def uniforms(seed: int | tuple, n_sims: int, balls_left: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    return rng.random((n_sims, balls_left, 8), dtype=np.float32)


def match_draws(seed: int | tuple, ctx: dict, n_sims: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    normal = rng.standard_normal((n_sims, 2))
    mean = np.asarray(ctx["match_mean"], dtype=np.float64)
    sd = np.asarray(ctx["match_sd"], dtype=np.float64)
    if mean.ndim == 1 and mean.shape[0] == n_sims:
        mean = mean[:, None]
    if sd.ndim == 1 and sd.shape[0] == n_sims:
        sd = sd[:, None]
    return np.asarray(mean + normal * sd, dtype=np.float64)


def _filled(value: Any, n: int, dtype: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=dtype)
    if arr.ndim == 0:
        return np.full(n, arr.item(), dtype=dtype)
    return np.array(np.broadcast_to(arr, (n,)), dtype=dtype, copy=True)


def _initial_stats(point: dict, key: str, n: int, p: int) -> np.ndarray:
    result = np.zeros((n, p), dtype=np.int32)
    if key not in point:
        return result
    arr = np.asarray(point[key], dtype=np.int32)
    if arr.ndim == 0:
        result.fill(arr.item())
    else:
        result[:] = np.broadcast_to(arr, (n, p))
    return result


def init_state(point: dict, n_sims: int) -> dict:
    runs_value = point.get("runs_needed", point.get("target"))
    balls_value = point.get(
        "balls_left", point.get("legal_balls_left", 120)
    )
    wkts_value = point.get("wkts", point.get("wickets_lost", 0))

    runs_needed = _filled(runs_value, n_sims, np.int32)
    balls_left = _filled(balls_value, n_sims, np.int32)
    wkts = _filled(wkts_value, n_sims, np.int32)
    striker = _filled(point.get("striker", 0), n_sims, np.int32)
    non_striker = _filled(point.get("non_striker", 1), n_sims, np.int32)

    p = int(point.get("P", point.get("n_players", 0)) or 0)
    for key in ("p_runs", "p_balls"):
        if key in point and np.asarray(point[key]).ndim:
            p = max(p, int(np.asarray(point[key]).shape[-1]))
    if "players" in point:
        p = max(p, len(point["players"]))
    if p == 0:
        p = 11
    highest = max(int(striker.max(initial=0)), int(non_striker.max(initial=0)))
    p = max(p, highest + 1)

    p_runs = _initial_stats(point, "p_runs", n_sims, p)
    p_balls = _initial_stats(point, "p_balls", n_sims, p)

    if "p_runs" not in point and "batter_runs" in point:
        value = np.asarray(point["batter_runs"], dtype=np.int32)
        if value.ndim == 0:
            p_runs[np.arange(n_sims), striker] = value.item()
        else:
            p_runs[:] = np.broadcast_to(value, (n_sims, p))
    if "p_balls" not in point and "batter_balls" in point:
        value = np.asarray(point["batter_balls"], dtype=np.int32)
        if value.ndim == 0:
            p_balls[np.arange(n_sims), striker] = value.item()
        else:
            p_balls[:] = np.broadcast_to(value, (n_sims, p))

    for key, target, indices in (
        ("non_striker_runs", p_runs, non_striker),
        ("non_striker_balls", p_balls, non_striker),
    ):
        if key in point:
            target[np.arange(n_sims), indices] = _filled(
                point[key], n_sims, np.int32
            )

    return {
        "runs_needed": runs_needed,
        "balls_left": balls_left,
        "wkts": wkts,
        "striker": striker,
        "non_striker": non_striker,
        "next_ptr": np.zeros(n_sims, dtype=np.int32),
        "p_runs": p_runs,
        "p_balls": p_balls,
        "out": np.zeros((n_sims, p), dtype=bool),
    }


def _copy_state(state: dict) -> dict:
    return {
        key: value.copy() if isinstance(value, np.ndarray) else value
        for key, value in state.items()
    }


def _live(state: dict) -> np.ndarray:
    return (
        (state["runs_needed"] > 0)
        & (state["wkts"] < 10)
        & (state["balls_left"] > 0)
    )


def _swap_strike(state: dict, rows: np.ndarray) -> None:
    if rows.size == 0:
        return
    old = state["striker"][rows].copy()
    state["striker"][rows] = state["non_striker"][rows]
    state["non_striker"][rows] = old


def swap(state: dict, ctx: dict, mask: np.ndarray, slot: np.ndarray) -> dict:
    result = _copy_state(state)
    order = np.asarray(ctx["order"], dtype=np.int32).reshape(-1)
    eligible = (
        np.asarray(mask, dtype=bool)
        & (result["next_ptr"] < order.size)
        & (result["wkts"] < 9)
        & (result["runs_needed"] > 0)
        & (result["balls_left"] > 0)
    )
    rows = np.flatnonzero(eligible)
    if rows.size == 0:
        return result

    slots = np.asarray(slot, dtype=np.int32)[rows]
    outgoing = np.where(
        slots == 0, result["striker"][rows], result["non_striker"][rows]
    )
    incoming = order[result["next_ptr"][rows]]

    result["out"][rows, outgoing] = True
    result["wkts"][rows] += 1
    result["next_ptr"][rows] += 1

    striker_rows = rows[slots == 0]
    non_striker_rows = rows[slots != 0]
    result["striker"][striker_rows] = incoming[slots == 0]
    result["non_striker"][non_striker_rows] = incoming[slots != 0]

    result["p_runs"][rows, incoming] = 0
    result["p_balls"][rows, incoming] = 0
    result["out"][rows, incoming] = False
    return result


def _prob_values(raw: Any) -> Any:
    if isinstance(raw, dict):
        for key in ("p", "prob", "probability", "probs", "probabilities"):
            if key in raw:
                return raw[key]
    if isinstance(raw, pd.DataFrame):
        for key in ("p", "prob", "probability", "probs"):
            if key in raw:
                return raw[key].to_numpy()
    arr = np.asarray(raw)
    if arr.dtype.names:
        for key in ("p", "prob", "probability", "probs"):
            if key in arr.dtype.names:
                return arr[key]
    return raw


def _categorical(
    probabilities: Any,
    u: np.ndarray,
    over_idx: np.ndarray | None = None,
) -> np.ndarray:
    p = np.asarray(_prob_values(probabilities), dtype=np.float64)
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    if u.size == 0:
        return np.empty(0, dtype=np.intp)

    if p.ndim == 1:
        cdf = np.cumsum(p)
        categories = (u[:, None] >= cdf[:-1][None, :]).sum(axis=1)
        width = p.size
    elif p.ndim == 2:
        if over_idx is not None and p.shape[0] == 20:
            rows = p[np.asarray(over_idx, dtype=np.intp)]
        elif p.shape[0] == u.size:
            rows = p
        elif p.shape[0] == 1:
            rows = np.broadcast_to(p, (u.size, p.shape[1]))
        else:
            raise ValueError("Probability rows do not match simulation rows")
        cdf = np.cumsum(rows, axis=1)
        categories = (u[:, None] >= cdf[:, :-1]).sum(axis=1)
        width = p.shape[1]
    else:
        raise ValueError("Categorical probabilities must be one- or two-dimensional")

    if width == 0:
        raise ValueError("Categorical distribution has no outcomes")
    return np.clip(categories, 0, width - 1).astype(np.intp)


def _default_illegal_outcomes(count: int) -> np.ndarray:
    base = np.asarray(
        [
            (1, 0, 0, 0),
            (1, 0, 1, 0),
            (0, 0, 1, 1),
            (2, 0, 1, 0),
        ],
        dtype=np.int32,
    )
    if count <= len(base):
        return base[:count].copy()
    extra = np.repeat(base[-1:], count - len(base), axis=0)
    return np.concatenate((base, extra), axis=0)


def _illegal_spec(extras: dict) -> tuple[Any, np.ndarray]:
    raw = extras["illegal_p"]
    outcomes = None
    for key in ("illegal_outcomes", "illegal_values", "illegal"):
        if key in extras:
            outcomes = extras[key]
            break

    probabilities = raw
    if isinstance(raw, dict):
        probabilities = _prob_values(raw)
        for key in ("outcomes", "values"):
            if outcomes is None and key in raw:
                outcomes = raw[key]
    elif isinstance(raw, pd.DataFrame):
        probabilities = _prob_values(raw)
        columns = ["team_runs", "batter_runs", "faced", "wicket"]
        if outcomes is None and all(column in raw for column in columns):
            outcomes = raw[columns].to_numpy()
    else:
        arr = np.asarray(raw)
        if arr.dtype.names:
            probabilities = _prob_values(raw)
            columns = ("team_runs", "batter_runs", "faced", "wicket")
            if outcomes is None and all(name in arr.dtype.names for name in columns):
                outcomes = np.column_stack([arr[name] for name in columns])
        elif outcomes is None and arr.ndim == 2 and arr.shape[1] == 5:
            numeric = np.asarray(arr, dtype=np.float64)
            if np.isclose(numeric[:, 0].sum(), 1.0):
                probabilities = numeric[:, 0]
                outcomes = numeric[:, 1:]
            elif np.isclose(numeric[:, -1].sum(), 1.0):
                probabilities = numeric[:, -1]
                outcomes = numeric[:, :4]

    p = np.asarray(_prob_values(probabilities))
    count = p.shape[-1]
    if outcomes is None:
        outcomes = _default_illegal_outcomes(count)
    outcomes = np.asarray(outcomes, dtype=np.int32)
    if outcomes.ndim == 1:
        outcomes = outcomes.reshape(1, -1)
    if outcomes.shape[1] != 4 or outcomes.shape[0] < count:
        raise ValueError("Illegal outcomes must have shape (categories, 4)")
    return probabilities, outcomes


def _category_spec(extras: dict, prefix: str) -> tuple[Any, Any]:
    raw = extras[f"{prefix}_p"]
    values = extras.get(f"{prefix}_runs")
    if isinstance(raw, dict):
        if values is None:
            values = raw.get("runs", raw.get("values"))
        raw = _prob_values(raw)
    return raw, values


def _row_param(
    value: Any,
    over_idx: np.ndarray,
    rows: np.ndarray,
    n_sims: int,
) -> Any:
    arr = np.asarray(value)
    if arr.ndim == 0:
        return arr.item()
    if arr.size == 1:
        return arr.reshape(-1)[0]
    if over_idx is not None and arr.shape[0] == 20:
        return arr[over_idx]
    if arr.shape[0] == n_sims:
        return arr[rows]
    return value


def _context_rows(value: Any, rows: np.ndarray, n_sims: int) -> Any:
    arr = np.asarray(value)
    if arr.ndim and arr.shape[0] == n_sims:
        return arr[rows]
    return value


def _trace_pre(state: dict, row: int) -> dict:
    striker = int(state["striker"][row])
    balls_left = int(state["balls_left"][row])
    return {
        "striker_idx": striker,
        "non_striker_idx": int(state["non_striker"][row]),
        "runs_needed_pre": int(state["runs_needed"][row]),
        "balls_left_pre": balls_left,
        "wkts_pre": int(state["wkts"][row]),
        "batter_runs_pre": int(state["p_runs"][row, striker]),
        "batter_balls_pre": int(state["p_balls"][row, striker]),
        "over": int(np.clip(20 - (balls_left - 1) // 6, 1, 20)),
    }


def _trace_append(
    trace: list,
    pre: dict,
    *,
    legal: bool,
    delivery_class: int,
    team_runs: int,
    batter_runs: int,
    faced: int,
    wicket: bool,
    player_out: int,
) -> None:
    record = dict(pre)
    record.update(
        legal=legal,
        delivery_class=int(delivery_class),
        team_runs=int(team_runs),
        delivery_batter_runs=int(batter_runs),
        faced=int(faced),
        wicket=bool(wicket),
        player_out_idx=int(player_out),
    )
    trace.append(record)


def _play_over(
    m: Any,
    ctx: dict,
    point: dict,
    state: dict,
    u: np.ndarray,
    match_eff: Any,
    trace: list | None,
) -> dict:
    s = _copy_state(state)
    n_sims = s["runs_needed"].size
    if u.ndim != 3 or u.shape[0] != n_sims or u.shape[2] != 8:
        raise ValueError("u must have shape (n_sims, over_balls, 8)")
    if trace is not None and n_sims != 1:
        raise ValueError("Delivery tracing requires n_sims == 1")

    extras = m.extras
    order = np.asarray(ctx["order"], dtype=np.int32).reshape(-1)
    order_size = int(order.size)
    batter_eff = np.asarray(ctx["batter_eff"])

    for b in range(u.shape[1]):
        live = _live(s)
        if not live.any():
            break

        over_idx = np.clip(20 - (s["balls_left"] - 1) // 6 - 1, 0, 19)
        p_ill = np.asarray(extras["p_illegal"])[over_idx]
        illegal_u = u[:, b, 0]
        n_ill = (illegal_u < p_ill).astype(np.int8)
        n_ill += (illegal_u < p_ill**2).astype(np.int8)
        n_ill += (illegal_u < p_ill**3).astype(np.int8)

        for j in range(3):
            active = np.flatnonzero(live & (j < n_ill))
            if active.size == 0:
                continue

            pre = _trace_pre(s, 0) if trace is not None else None
            probabilities, outcomes = _illegal_spec(extras)
            categories = _categorical(
                probabilities, u[active, b, 1 + j], over_idx[active]
            )
            values = outcomes[categories]
            team_runs = values[:, 0].astype(np.int32, copy=False)
            batter_runs = values[:, 1].astype(np.int32, copy=False)
            faced = values[:, 2].astype(np.int32, copy=False)
            old_striker = s["striker"][active].copy()

            s["runs_needed"][active] -= team_runs
            s["p_runs"][active, old_striker] += batter_runs
            s["p_balls"][active, old_striker] += faced

            wicket_positions = np.flatnonzero(values[:, 3] != 0)
            if wicket_positions.size:
                wicket_rows = active[wicket_positions]
                outgoing = old_striker[wicket_positions]
                s["wkts"][wicket_rows] += 1
                s["out"][wicket_rows, outgoing] = True

                replace = (
                    (s["wkts"][wicket_rows] < 10)
                    & (s["next_ptr"][wicket_rows] < order_size)
                )
                ended_rows = wicket_rows[~replace]
                s["wkts"][ended_rows] = 10

                replacement_rows = wicket_rows[replace]
                if replacement_rows.size:
                    incoming = order[s["next_ptr"][replacement_rows]]
                    s["next_ptr"][replacement_rows] += 1
                    s["striker"][replacement_rows] = incoming
                    s["p_runs"][replacement_rows, incoming] = 0
                    s["p_balls"][replacement_rows, incoming] = 0
                    s["out"][replacement_rows, incoming] = False

            _swap_strike(s, active[(team_runs & 1) != 0])

            if trace is not None:
                wicket = bool(values[0, 3] != 0)
                _trace_append(
                    trace,
                    pre,
                    legal=False,
                    delivery_class=-1,
                    team_runs=values[0, 0],
                    batter_runs=values[0, 1],
                    faced=values[0, 2],
                    wicket=wicket,
                    player_out=int(old_striker[0]) if wicket else -1,
                )
            live = _live(s)

        rows = np.flatnonzero(live)
        if rows.size == 0:
            break

        pre = _trace_pre(s, 0) if trace is not None else None
        old_striker = s["striker"][rows].copy()
        old_non_striker = s["non_striker"][rows].copy()
        old_balls_left = s["balls_left"][rows].copy()
        over_num = 20 - (old_balls_left - 1) // 6
        legal_over_idx = np.clip(over_num - 1, 0, 19)
        rrr = np.minimum(
            36.0,
            6.0 * s["runs_needed"][rows] / np.maximum(old_balls_left, 1),
        )

        probabilities = m.probs(
            over_num,
            s["p_balls"][rows, old_striker],
            rrr,
            s["wkts"][rows],
            _context_rows(point["season"], rows, n_sims),
            batter_eff[old_striker],
            _context_rows(match_eff, rows, n_sims),
        )
        classes = _categorical(probabilities, u[rows, b, 4])
        count = rows.size
        team_runs = np.zeros(count, dtype=np.int32)
        batter_runs = np.zeros(count, dtype=np.int32)

        s["balls_left"][rows] -= 1
        s["p_balls"][rows, old_striker] += 1

        positions = np.flatnonzero(classes == 0)
        if positions.size:
            selected = rows[positions]
            raw_p, values = _category_spec(extras, "dot")
            categories = _categorical(
                raw_p, u[selected, b, 5], legal_over_idx[positions]
            )
            if values is None:
                team_runs[positions] = categories.astype(np.int32)
            else:
                team_runs[positions] = np.asarray(values, dtype=np.int32)[
                    categories
                ]

        run_class = (
            (classes == 1)
            | (classes == 2)
            | (classes == 3)
            | (classes == 5)
        )
        team_runs[run_class] = _RUNS[classes[run_class]]
        batter_runs[run_class] = _RUNS[classes[run_class]]

        positions = np.flatnonzero(classes == 4)
        if positions.size:
            selected = rows[positions]
            p_five = _row_param(
                extras["p_five"], legal_over_idx[positions], selected, n_sims
            )
            runs = np.where(u[selected, b, 5] < p_five, 5, 4).astype(
                np.int32
            )
            team_runs[positions] = runs
            batter_runs[positions] = runs

        positions = np.flatnonzero(classes == 6)
        if positions.size:
            selected = rows[positions]
            raw_p, values = _category_spec(extras, "wkt")
            categories = _categorical(
                raw_p, u[selected, b, 5], legal_over_idx[positions]
            )
            if values is None:
                team_runs[positions] = categories.astype(np.int32)
            else:
                team_runs[positions] = np.asarray(values, dtype=np.int32)[
                    categories
                ]

        s["runs_needed"][rows] -= team_runs
        s["p_runs"][rows, old_striker] += batter_runs
        _swap_strike(
            s, rows[(classes != 6) & ((team_runs & 1) != 0)]
        )

        player_out = np.full(count, -1, dtype=np.int32)
        wicket_positions = np.flatnonzero(classes == 6)
        if wicket_positions.size:
            wicket_rows = rows[wicket_positions]
            wicket_overs = legal_over_idx[wicket_positions]
            p_nonstriker = _row_param(
                extras["p_nonstriker_out"], wicket_overs, wicket_rows, n_sims
            )
            nonstriker_out = u[wicket_rows, b, 6] < p_nonstriker
            outgoing = np.where(
                nonstriker_out,
                old_non_striker[wicket_positions],
                old_striker[wicket_positions],
            )
            s["wkts"][wicket_rows] += 1
            s["out"][wicket_rows, outgoing] = True
            player_out[wicket_positions] = outgoing

            replace = (
                (s["wkts"][wicket_rows] < 10)
                & (s["next_ptr"][wicket_rows] < order_size)
            )
            s["wkts"][wicket_rows[~replace]] = 10

            replacement_positions = np.flatnonzero(replace)
            if replacement_positions.size:
                replacement_rows = wicket_rows[replacement_positions]
                incoming = order[s["next_ptr"][replacement_rows]]
                s["next_ptr"][replacement_rows] += 1
                s["p_runs"][replacement_rows, incoming] = 0
                s["p_balls"][replacement_rows, incoming] = 0
                s["out"][replacement_rows, incoming] = False

                nonstriker_replacements = nonstriker_out[replacement_positions]
                ns_rows = replacement_rows[nonstriker_replacements]
                st_rows = replacement_rows[~nonstriker_replacements]
                s["non_striker"][ns_rows] = incoming[
                    nonstriker_replacements
                ]
                s["striker"][st_rows] = incoming[~nonstriker_replacements]

                continuation = (
                    (b < u.shape[1] - 1)
                    & (s["balls_left"][replacement_rows] > 0)
                    & (s["runs_needed"][replacement_rows] > 0)
                )
                decision_positions = np.flatnonzero(
                    continuation & ~nonstriker_replacements
                )
                if decision_positions.size:
                    decision_rows = replacement_rows[decision_positions]
                    pns_values = np.broadcast_to(
                        np.asarray(p_nonstriker, dtype=np.float64),
                        (wicket_rows.size,),
                    )
                    original_positions = replacement_positions[
                        decision_positions
                    ]
                    pns = pns_values[original_positions]
                    rescaled = (
                        u[decision_rows, b, 6].astype(np.float64) - pns
                    ) / np.maximum(1.0 - pns, 1e-12)
                    decision_overs = wicket_overs[original_positions]
                    p_new = _row_param(
                        extras["p_new_takes_strike"],
                        decision_overs,
                        decision_rows,
                        n_sims,
                    )
                    takes_strike = rescaled < p_new
                    cross_rows = decision_rows[~takes_strike]
                    s["striker"][cross_rows] = s["non_striker"][cross_rows]
                    s["non_striker"][cross_rows] = incoming[
                        decision_positions
                    ][~takes_strike]

        if trace is not None:
            wicket = bool(classes[0] == 6)
            _trace_append(
                trace,
                pre,
                legal=True,
                delivery_class=classes[0],
                team_runs=team_runs[0],
                batter_runs=batter_runs[0],
                faced=1,
                wicket=wicket,
                player_out=int(player_out[0]) if wicket else -1,
            )

        boundary_rows = np.flatnonzero(
            _live(s) & ((s["balls_left"] % 6) == 0)
        )
        _swap_strike(s, boundary_rows)

    return s


def play_over(
    m: Any,
    ctx: dict,
    point: dict,
    state: dict,
    u: np.ndarray,
    match_eff: Any,
) -> dict:
    return _play_over(m, ctx, point, state, u, match_eff, None)


def outcome(state: dict) -> np.ndarray:
    runs_needed = state["runs_needed"]
    result = np.zeros(runs_needed.shape, dtype=np.float64)
    result[runs_needed == 1] = 0.5
    result[runs_needed <= 0] = 1.0
    return result


def _player_index(value: Any, players: list[str], default: int) -> int:
    lookup = {str(name): i for i, name in enumerate(players)}
    if str(value) in lookup:
        return lookup[str(value)]
    if isinstance(value, (int, np.integer)):
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _player_name(players: list[str], index: int) -> str:
    if 0 <= index < len(players):
        return str(players[index])
    return ""


def _meta_frame(meta: pd.DataFrame | list[dict]) -> pd.DataFrame:
    if isinstance(meta, pd.DataFrame):
        return meta
    return pd.DataFrame(list(meta))


def synthesize(
    m: Any, meta: pd.DataFrame | list[dict], sides: dict, seed: int | tuple
) -> pd.DataFrame:
    columns = list(build.COLUMNS)
    matches = _meta_frame(meta)
    if matches.empty:
        return pd.DataFrame(columns=columns)

    children = np.random.SeedSequence(seed).spawn(len(matches))
    output: list[dict] = []

    for match_number, (_, info) in enumerate(matches.iterrows()):
        match_id = info["match_id"]
        side = sides[match_id]
        players = list(side["players"])
        batter_eff = np.asarray(side["batter_eff"], dtype=np.float64)
        order = np.asarray(side["order"], dtype=np.int32).reshape(-1)
        p = max(len(players), int(batter_eff.shape[0]))

        striker = _player_index(info["striker"], players, 0)
        non_striker = _player_index(info["non_striker"], players, 1)
        order = order[(order != striker) & (order != non_striker)]
        point = {
            "season": info["season"],
            "runs_needed": int(info["target"]),
            "balls_left": 120,
            "wkts": 0,
            "striker": striker,
            "non_striker": non_striker,
            "P": p,
        }
        state = init_state(point, 1)
        ctx = {"order": order, "batter_eff": batter_eff}
        rng = np.random.default_rng(children[match_number])
        mean, sd = m.match_effect(pd.DataFrame(columns=columns))
        match_eff = (
            np.asarray(mean, dtype=np.float64).reshape(1, 2)
            + rng.standard_normal((1, 2))
            * np.asarray(sd, dtype=np.float64).reshape(1, 2)
        )
        random_deliveries = rng.random((120, 8), dtype=np.float32)

        records: list[dict] = []
        first_uniform = 0
        for _ in range(20):
            if not bool(_live(state)[0]):
                break
            remaining = int(state["balls_left"][0])
            over_balls = remaining % 6
            if over_balls == 0:
                over_balls = min(6, remaining)
            over_u = random_deliveries[
                first_uniform : first_uniform + over_balls
            ][None, :, :]
            first_uniform += over_balls
            state = _play_over(
                m, ctx, point, state, over_u, match_eff, records
            )

        converted: list[dict] = []
        previous_over = None
        ball_seq = 0
        for record in records:
            over = int(record["over"])
            if over != previous_over:
                ball_seq = 1
                previous_over = over
            else:
                ball_seq += 1

            striker_idx = int(record["striker_idx"])
            non_striker_idx = int(record["non_striker_idx"])
            batter_name = _player_name(players, striker_idx)
            non_striker_name = _player_name(players, non_striker_idx)
            out_name = _player_name(
                players, int(record["player_out_idx"])
            )
            legal = bool(record["legal"])
            faced = int(record["faced"])
            team_runs = int(record["team_runs"])
            runs_batter = int(record["delivery_batter_runs"])
            wicket = bool(record["wicket"])
            delivery_class = int(record["delivery_class"])
            extra_type = ""
            if not legal:
                extra_type = "no ball" if faced else "wide"

            extra_runs = team_runs - runs_batter
            is_wide = (not legal) and (faced == 0)
            is_noball = (not legal) and (faced != 0)
            wides = int(extra_runs) if is_wide else 0
            noballs = int(max(extra_runs, 1)) if is_noball else 0
            byes = int(extra_runs) if (legal and extra_runs > 0) else 0
            legbyes = 0
            penalty = 0
            wicket_type = "caught" if wicket else ""

            row = {
                "match_id": match_id,
                "date": info.get("date", ""),
                "season": info["season"],
                "venue": info.get("venue", ""),
                "batting_team": info.get("batting_team", ""),
                "bowling_team": info.get("bowling_team", ""),
                "target": int(info["target"]),
                "innings": 2,
                "inning": 2,
                "over": over,
                "ball_seq": ball_seq,
                "batter": batter_name,
                "striker": batter_name,
                "non_striker": non_striker_name,
                "bowler": "",
                "runs_needed": int(record["runs_needed_pre"]),
                "legal_balls_left": max(int(record["balls_left_pre"]), 1),
                "wickets_lost": int(record["wkts_pre"]),
                "batter_runs": int(record["batter_runs_pre"]),
                "batter_balls": int(record["batter_balls_pre"]),
                "legal": legal,
                "is_legal": legal,
                "illegal": not legal,
                "class": delivery_class,
                "cls": delivery_class,
                "class_id": delivery_class,
                "outcome_class": delivery_class,
                "team_runs": team_runs,
                "runs_team": team_runs,
                "runs_total": team_runs,
                "total_runs": team_runs,
                "runs_batter": runs_batter,
                "delivery_batter_runs": runs_batter,
                "runs_extras": team_runs - runs_batter,
                "extra_runs": team_runs - runs_batter,
                "extras": team_runs - runs_batter,
                "wides": wides,
                "noballs": noballs,
                "byes": byes,
                "legbyes": legbyes,
                "penalty": penalty,
                "faced": faced,
                "wicket": wicket,
                "is_wicket": wicket,
                "player_out": out_name,
                "who_out": out_name,
                "next_batter": "",
                "extra_type": extra_type,
                "kind": "legal" if legal else extra_type,
                "wide": (not legal) and faced == 0,
                "is_wide": (not legal) and faced == 0,
                "no_ball": (not legal) and faced != 0,
                "noball": (not legal) and faced != 0,
                "wicket_type": wicket_type,
                "wicket_kind": "",
                "dismissal": "",
                "dot_runs": team_runs if legal and delivery_class == 0 else 0,
                "wkt_runs": team_runs if legal and delivery_class == 6 else 0,
                "illegal_team_runs": 0 if legal else team_runs,
                "illegal_batter_runs": 0 if legal else runs_batter,
                "illegal_faced": 0 if legal else faced,
                "illegal_wicket": wicket and not legal,
            }
            converted.append(row)

        for i, record in enumerate(records):
            if not record["wicket"] or i + 1 >= len(records):
                continue
            old_pair = {
                int(record["striker_idx"]),
                int(record["non_striker_idx"]),
            }
            following = records[i + 1]
            candidates = (
                int(following["striker_idx"]),
                int(following["non_striker_idx"]),
            )
            for candidate in candidates:
                if candidate not in old_pair:
                    converted[i]["next_batter"] = _player_name(
                        players, candidate
                    )
                    break

        output.extend(converted)

    frame = pd.DataFrame.from_records(output)
    for column in columns:
        if column not in frame:
            frame[column] = ""
    return frame.loc[:, columns]
