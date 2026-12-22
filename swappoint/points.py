import json
from pathlib import Path

import numpy as np
import pandas as pd


_POINT_COLUMNS = [
    "match_id",
    "season",
    "over",
    "runs_needed",
    "balls_left",
    "wkts",
    "striker",
    "non_striker",
    "s_runs",
    "s_balls",
    "ns_runs",
    "ns_balls",
    "slow_slot",
]
_SQUAD_COLUMNS = [
    "match_id",
    "team",
    "player",
    "sub_innings",
    "sub_over",
    "sub_ball",
    "out_innings",
    "out_over",
    "out_ball",
]
_POSITION_MEANS_CACHE: dict[tuple, dict[str, float]] = {}
_POSITION_MEANS_CACHE_LIMIT = 4096


def _slow_slot(s_runs: int, s_balls: int, ns_runs: int, ns_balls: int):
    s_qualifies = s_balls >= 10 and 100 * s_runs < 120 * s_balls
    ns_qualifies = ns_balls >= 10 and 100 * ns_runs < 120 * ns_balls
    if not s_qualifies and not ns_qualifies:
        return None
    if s_qualifies and not ns_qualifies:
        return 0
    if ns_qualifies and not s_qualifies:
        return 1

    left = s_runs * ns_balls
    right = ns_runs * s_balls
    if left < right:
        return 0
    if left > right:
        return 1
    if s_balls > ns_balls:
        return 0
    if ns_balls > s_balls:
        return 1
    return 0


def decision_points(df: pd.DataFrame) -> pd.DataFrame:
    points = []

    for match_id, match in df.groupby("match_id", sort=False):
        n = len(match)
        if n == 0:
            continue

        overs = match["over"].to_numpy()
        first = np.empty(n, dtype=bool)
        first[0] = True
        if n > 1:
            first[1:] = overs[1:] != overs[:-1]

        strikers = match["striker"].to_numpy()
        non_strikers = match["non_striker"].to_numpy()
        seasons = match["season"].to_numpy()
        runs_needed = match["runs_needed"].to_numpy()
        legal_balls_left = match["legal_balls_left"].to_numpy()
        wickets_lost = match["wickets_lost"].to_numpy()
        batter_runs = (
            pd.to_numeric(match["runs_batter"], errors="coerce")
            .fillna(0)
            .to_numpy(dtype=float)
        )
        wides = (
            pd.to_numeric(match["wides"], errors="coerce")
            .fillna(0)
            .to_numpy(dtype=float)
        )
        balls_faced = (wides == 0).astype(np.int64)

        stats = {}
        for i in range(n):
            over = overs[i]
            if first[i] and 11 <= over <= 19:
                wkts = wickets_lost[i]
                if not pd.isna(wkts) and wkts <= 8:
                    striker = strikers[i]
                    non_striker = non_strikers[i]
                    s_runs, s_balls = stats.get(striker, (0, 0))
                    ns_runs, ns_balls = stats.get(non_striker, (0, 0))
                    slow_slot = _slow_slot(s_runs, s_balls, ns_runs, ns_balls)
                    if slow_slot is not None:
                        points.append(
                            (
                                match_id,
                                seasons[i],
                                int(over),
                                runs_needed[i],
                                legal_balls_left[i],
                                wkts,
                                striker,
                                non_striker,
                                s_runs,
                                s_balls,
                                ns_runs,
                                ns_balls,
                                slow_slot,
                            )
                        )

            striker = strikers[i]
            old_runs, old_balls = stats.get(striker, (0, 0))
            stats[striker] = (
                old_runs + int(batter_runs[i]),
                old_balls + int(balls_faced[i]),
            )

    return pd.DataFrame(points, columns=_POINT_COLUMNS)


def load_squads(raw_dir: str | Path) -> pd.DataFrame:
    entries = {}

    for path in sorted(Path(raw_dir).glob("*.json")):
        match_id = path.stem
        with path.open(encoding="utf-8") as f:
            payload = json.load(f)

        players = payload.get("info", {}).get("players", {}) or {}
        for team, team_players in players.items():
            for player in team_players:
                key = (match_id, team, player)
                if key not in entries:
                    entries[key] = (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)

        for sub_innings, innings in enumerate(payload.get("innings", []), 1):
            if sub_innings > 2:
                break
            if innings.get("super_over", False):
                continue

            for oi, over_obj in enumerate(innings.get("overs", [])):
                sub_over = int(over_obj.get("over", oi)) + 1
                for bi, delivery in enumerate(over_obj.get("deliveries", [])):
                    sub_ball = bi + 1
                    replacements = delivery.get("replacements", {}).get("match", [])
                    for replacement in replacements:
                        team = replacement.get("team")
                        if team is None:
                            continue

                        player_in = replacement.get("in")
                        if player_in is not None:
                            sub_time = (sub_innings, sub_over, sub_ball)
                            key = (match_id, team, player_in)
                            current = entries.get(key)
                            if current is None:
                                entries[key] = sub_time + (np.nan, np.nan, np.nan)
                            elif pd.isna(current[0]) or sub_time < current[:3]:
                                entries[key] = sub_time + current[3:]

                        player_out = replacement.get("out")
                        if player_out is not None:
                            out_time = (sub_innings, sub_over, sub_ball)
                            key = (match_id, team, player_out)
                            current = entries.get(key)
                            if current is None:
                                entries[key] = (np.nan, np.nan, np.nan) + out_time
                            elif pd.isna(current[3]) or out_time < current[3:]:
                                entries[key] = current[:3] + out_time

    records = [
        (match_id, team, player, *entry)
        for (match_id, team, player), entry in entries.items()
    ]
    return pd.DataFrame(records, columns=_SQUAD_COLUMNS)


def _batting_team(df: pd.DataFrame, squads: pd.DataFrame, match_id):
    teams = df.loc[df["match_id"].eq(match_id), "batting_team"].dropna()
    if not teams.empty:
        return teams.iloc[0]
    teams = squads.loc[squads["match_id"].eq(match_id), "team"].dropna()
    if not teams.empty:
        return teams.iloc[0]
    return None


def _position_means(
    train: pd.DataFrame, players: list[str]
) -> dict[str, float]:
    wanted = set(players)
    totals = {player: [0, 0] for player in players}

    for _, match in train.groupby("match_id", sort=False):
        seen = set()
        position = 0
        pairs = match[["striker", "non_striker"]].itertuples(
            index=False, name=None
        )
        for striker, non_striker in pairs:
            for player in (striker, non_striker):
                if pd.isna(player) or player in seen:
                    continue
                seen.add(player)
                position += 1
                if player in wanted:
                    totals[player][0] += position
                    totals[player][1] += 1

    return {
        player: total / count
        for player, (total, count) in totals.items()
        if count
    }


def side(
    df: pd.DataFrame,
    squads: pd.DataFrame,
    m,
    match_id: str,
    seasons: list[int] | set[int],
) -> dict:
    batting_team = _batting_team(df, squads, match_id)
    squad_mask = squads["match_id"].eq(match_id)
    if batting_team is not None:
        squad_mask &= squads["team"].eq(batting_team)
    players = list(
        dict.fromkeys(squads.loc[squad_mask, "player"].dropna().tolist())
    )

    batter_eff = np.asarray(m.batter_effect(players), dtype=float)

    cache_key = (
        id(df),
        len(df),
        str(match_id),
        tuple(sorted(int(s) for s in seasons)),
    )
    means = _POSITION_MEANS_CACHE.get(cache_key)
    if means is None:
        train_mask = df["season"].isin(seasons) & df["match_id"].ne(match_id)
        train = df.loc[
            train_mask, ["match_id", "striker", "non_striker"]
        ]
        means = _position_means(train, players)
        if len(_POSITION_MEANS_CACHE) > _POSITION_MEANS_CACHE_LIMIT:
            _POSITION_MEANS_CACHE.clear()
        _POSITION_MEANS_CACHE[cache_key] = means
    order = sorted(
        range(len(players)),
        key=lambda i: (means.get(players[i], 11.0), players[i]),
    )

    return {
        "players": players,
        "batter_eff": batter_eff,
        "order": np.array(order, dtype=int),
    }


def _sub_available(squad_row, over: int) -> bool:
    if pd.isna(squad_row.sub_innings):
        sub_ok = True
    else:
        sub_innings = int(squad_row.sub_innings)
        if sub_innings == 1:
            sub_ok = True
        elif sub_innings != 2:
            sub_ok = False
        else:
            sub_over = int(squad_row.sub_over)
            sub_ball = int(squad_row.sub_ball)
            sub_ok = sub_over < over or (sub_over == over and sub_ball == 1)
    if not sub_ok:
        return False

    out_innings = getattr(squad_row, "out_innings", np.nan)
    if pd.isna(out_innings):
        return True
    out_innings = int(out_innings)
    if out_innings == 1:
        return False
    if out_innings != 2:
        return False
    out_over = int(getattr(squad_row, "out_over", np.nan))
    out_ball = int(getattr(squad_row, "out_ball", np.nan))
    if out_over < over or (out_over == over and out_ball == 1):
        return False
    return True


def context(
    df: pd.DataFrame,
    squads: pd.DataFrame,
    m,
    row,
    seasons: list[int] | set[int],
) -> tuple[dict, dict]:
    match_id = row["match_id"]
    over = int(row["over"])
    pre_df = df[(df["match_id"] == match_id) & (df["over"] < over)]

    side_info = side(df, squads, m, match_id, seasons)
    players = side_info["players"]
    batter_eff = side_info["batter_eff"]
    player_index = {player: i for i, player in enumerate(players)}

    batting_team = _batting_team(df, squads, match_id)
    squad_mask = squads["match_id"].eq(match_id)
    if batting_team is not None:
        squad_mask &= squads["team"].eq(batting_team)
    squad_mask &= squads["player"].isin(players)
    match_squad = squads.loc[squad_mask]

    available = {
        squad_row.player
        for squad_row in match_squad.itertuples(index=False)
        if _sub_available(squad_row, over)
    }
    appeared = set(pre_df["striker"].dropna())
    appeared.update(pre_df["non_striker"].dropna())
    appeared.update(
        player
        for player in (row["striker"], row["non_striker"])
        if pd.notna(player)
    )
    available.difference_update(appeared)

    pool_order = np.array(
        [i for i in side_info["order"] if players[i] in available],
        dtype=int,
    )
    order = pool_order.copy()
    replacement = -1
    if pool_order.size:
        best_pos = int(np.argmax(batter_eff[pool_order, 0]))
        best = int(pool_order[best_pos])
        order = np.concatenate(
            (
                np.array([best], dtype=int),
                pool_order[pool_order != best],
            )
        )
        replacement = int(order[0])

    match_mean, match_sd = m.match_effect(pre_df)

    p_runs = np.zeros(len(players), dtype=np.int64)
    p_balls = np.zeros(len(players), dtype=np.int64)
    if not pre_df.empty:
        strikers = pre_df["striker"]
        runs_by_player = (
            pd.to_numeric(pre_df["runs_batter"], errors="coerce")
            .fillna(0)
            .groupby(strikers)
            .sum()
        )
        balls_by_player = (
            pd.to_numeric(pre_df["wides"], errors="coerce")
            .fillna(0)
            .eq(0)
            .groupby(strikers)
            .sum()
        )
        for player, i in player_index.items():
            p_runs[i] = int(runs_by_player.get(player, 0))
            p_balls[i] = int(balls_by_player.get(player, 0))

    point = {
        "match_id": str(match_id),
        "season": int(row["season"]),
        "over": over,
        "runs_needed": int(row["runs_needed"]),
        "balls_left": int(row["balls_left"]),
        "wkts": int(row["wkts"]),
        "striker": int(player_index[row["striker"]]),
        "non_striker": int(player_index[row["non_striker"]]),
        "slow_slot": int(row["slow_slot"]),
        "p_runs": p_runs,
        "p_balls": p_balls,
    }
    ctx = {
        "players": players,
        "batter_eff": batter_eff,
        "order": order,
        "replacement": replacement,
        "match_mean": np.asarray(match_mean, dtype=float),
        "match_sd": np.asarray(match_sd, dtype=float),
    }
    return ctx, point
