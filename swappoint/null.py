"""Null-world calibration for the Swap Point gate.

Builds the Monte Carlo null distribution consumed by ``gate.gate_b``.  A single
generating model is fitted to the real data; replica datasets are synthesised
from that model, pushed through the unmodified analysis pipeline, and paired
with the *true* policy value of every decision point, computed under the
generating model itself.  Because a replica is generated and evaluated by the
same model, a flagged match whose true gain is non-positive at every decision
point is a false claim: the gate claims an edge the generating world does not
contain.  The pooled frequency of such events calibrates how much apparent
skill the null world can produce on its own.

Every stochastic step is seeded through ``pipeline.make_seed``, so a given
``(df, cfg, reps)`` triple reproduces identical output, and each completed
replica is cached on disk for resumability.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from swappoint import gate, model, pipeline, points, policy, simulate
from swappoint.pipeline import make_seed

__all__ = ["run"]

# Per-match metadata copied from the first ball of each match into the
# synthesiser's match records (``match_id`` comes from the group key).
_META_COLUMNS = (
    "season",
    "target",
    "striker",
    "non_striker",
    "date",
    "venue",
    "batting_team",
    "bowling_team",
)

_DEFAULT_N_PILOT = 200
_DEFAULT_MAX_ITEMS = 1000
_DEFAULT_N_SIMS = 400


def _as_season_list(values):
    """Normalise ``cfg['seasons']`` to a list, or ``None`` for all seasons."""
    if values is None:
        return None
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        return [values]
    return list(values)


def _build_meta_and_sides(df, squads, m_gen, all_seasons, seasons):
    """Match metadata and side tables for the synthesiser.

    Covers every match in ``df``, or only the matches of ``seasons`` when a
    restriction is configured (e.g. ``--quick``).
    """
    season_list = _as_season_list(seasons)
    scope = df if season_list is None else df[df["season"].isin(season_list)]

    meta: list[dict] = []
    sides: dict = {}
    for match_id, match_df in scope.groupby("match_id", sort=False):
        first_row = match_df.iloc[0]
        entry = {"match_id": match_id}
        entry.update({column: first_row[column] for column in _META_COLUMNS})
        meta.append(entry)
        sides[match_id] = points.side(df, squads, m_gen, match_id, all_seasons)
    return meta, sides


def _subsample_rows(frame: pd.DataFrame, max_items: int, seed: tuple[int, ...]) -> pd.DataFrame:
    """Deterministically keep at most ``max_items`` rows, preserving order."""
    if len(frame) <= max_items:
        return frame
    rng = np.random.default_rng(seed)
    keep = np.sort(rng.choice(len(frame), size=int(max_items), replace=False))
    return frame.iloc[keep]


def _match_flags(df_rep: pd.DataFrame) -> pd.Series:
    """Gate flags for a replica as a boolean Series indexed by ``match_id``."""
    flags = gate.flags(df_rep)
    return pd.Series(
        flags.to_numpy(dtype=bool),
        index=pd.Index(flags.index.astype(str), name="match_id"),
        dtype=bool,
        name="flag",
    )


def _true_nonpos(
    df_rep,
    squads,
    m_gen,
    pol_gen,
    all_seasons,
    seed,
    rep: int,
    n_sims: int,
    gains_rep: pd.DataFrame,
) -> pd.Series:
    """Per-replica truth: policy gain non-positive at every decision point?

    Returns a boolean Series indexed by the ``match_id`` values recorded in
    ``gains_rep``.  Matches without decision points are vacuously non-positive.
    """
    rows: list[dict] = []
    for _, row in points.decision_points(df_rep).iterrows():
        ctx, pt = points.context(df_rep, squads, m_gen, row, all_seasons)
        values = policy.values(
            m_gen,
            pol_gen,
            ctx,
            pt,
            n_sims,
            seed=make_seed(
                seed,
                f"null_{rep}",
                pt["season"],
                pt["match_id"],
                pt["over"],
                0,
                "true_val",
            ),
        )
        rows.append({"match_id": str(pt["match_id"]), "gain": float(values["gain"])})

    match_ids = pd.Index(gains_rep["match_id"].astype(str).unique(), name="match_id")
    if rows:
        true_gains = pd.DataFrame(rows, columns=["match_id", "gain"])
        nonpos = true_gains.groupby("match_id")["gain"].agg(
            lambda gains: bool((gains <= 0).all())
        )
    else:
        nonpos = pd.Series(dtype=bool)

    return pd.Series(
        [bool(nonpos.get(match_id, True)) for match_id in match_ids],
        index=match_ids,
        dtype=bool,
        name="true_nonpos",
    )


def _nonpos_frame(true_nonpos: pd.Series) -> pd.DataFrame:
    """Two-column frame (``match_id``, ``true_nonpos``) for CSV output."""
    return pd.DataFrame(
        {
            "match_id": true_nonpos.index.astype(str),
            "true_nonpos": true_nonpos.to_numpy(dtype=bool),
        }
    )


def _atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write ``frame`` to ``path`` atomically (temp file, then rename)."""
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _atomic_write_marker(path: Path) -> None:
    """Create the marker file ``path`` atomically (temp file, then rename)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("done\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_true_nonpos(path: Path) -> pd.Series:
    """Load a cached ``true_nonpos.csv`` back into a boolean Series."""
    frame = pd.read_csv(path, dtype={"match_id": str}, keep_default_na=False)
    column = frame["true_nonpos"]
    if not pd.api.types.is_bool_dtype(column):
        column = column.astype(str).str.strip().str.lower().isin(
            ("true", "t", "yes", "1", "1.0")
        )
    return pd.Series(
        column.to_numpy(dtype=bool),
        index=pd.Index(frame["match_id"].astype(str), name="match_id"),
        dtype=bool,
        name="true_nonpos",
    )


def _align_true_nonpos(true_nonpos: pd.Series, match_ids: pd.Series) -> pd.Series:
    """Reindex cached truth onto the match universe recorded in ``gains.csv``."""
    order = pd.Index(match_ids.astype(str).unique(), name="match_id")
    aligned = true_nonpos.reindex(order)
    if aligned.isna().any():
        aligned = aligned.fillna(True)
    return aligned.astype(bool)


def _pooled_counts(nulls):
    """Pooled ``(flagged_nonpos, total_nonpos, total_flagged)`` over replicas."""
    flagged_nonpos = 0
    total_nonpos = 0
    total_flagged = 0
    for rep_flags, rep_nonpos in nulls:
        flags, nonpos = rep_flags.align(rep_nonpos, join="outer", fill_value=False)
        flags = flags.astype(bool)
        nonpos = nonpos.astype(bool)
        total_flagged += int(flags.sum())
        total_nonpos += int(nonpos.sum())
        flagged_nonpos += int((flags & nonpos).sum())
    return flagged_nonpos, total_nonpos, total_flagged


def run(
    df: pd.DataFrame,
    squads: pd.DataFrame,
    cfg: dict,
    out_dir: str | Path,
    reps: int = 10,
) -> dict:
    """Run the null-world calibration for the gate.

    A generating model is fitted once to ``df``; for each replica ``r`` a
    dataset is synthesised from it, run through the unmodified analysis
    pipeline, and paired with the *true* policy value of every decision point,
    computed under the generating model itself.  A replica match whose true
    gain is non-positive at every decision point can never be a legitimate
    policy win, so any gate flag on such a match is a false claim.  The
    per-replica ``(flags, true_nonpos)`` pairs form the null distribution
    consumed by ``gate.gate_b``.

    Completed replicas are cached: a ``rep_XX`` directory holding ``DONE``,
    ``true_nonpos.csv`` and ``gains.csv`` is reloaded instead of recomputed.
    Synthesis is deterministic in the replica seed, so re-running it on resume
    to recover the gate flags reproduces the original replica exactly.

    Parameters
    ----------
    df:
        Ball-by-ball data containing the columns consumed by the rest of the
        package, including ``match_id``, ``season``, ``target``, ``striker``,
        ``non_striker``, ``date``, ``venue``, ``batting_team`` and
        ``bowling_team``.
    squads:
        Squad table forwarded to ``points.side`` / ``points.context``.
    cfg:
        Pipeline configuration.  This module reads ``seed``, ``gen_variant``
        (falling back to ``variant``), ``seasons`` (restrict the synthesised
        matches, e.g. ``--quick``), ``n_pilot``, ``max_items`` and ``n_sims``;
        every other key is forwarded to ``pipeline.run`` untouched.
    out_dir:
        Output directory; per-replica artefacts go to ``rep_XX`` folders.
    reps:
        Number of null replicas.

    Returns
    -------
    dict
        ``reps``: number of replicas;
        ``nulls``: list of ``(flags, true_nonpos)`` boolean Series indexed by
        ``match_id`` (as ``str``), one per replica, ready for
        ``gate.gate_b(real_flags, nulls)``;
        ``null_rate``: pooled flagged-and-truly-non-positive matches over
        pooled truly-non-positive matches (``0.0`` when there are none);
        ``false_claim_share``: pooled flagged-and-truly-non-positive matches
        over pooled flagged matches (``0.0`` when nothing is flagged);
        ``total_nonpos``: pooled number of truly non-positive matches;
        ``flagged_nonpos``: pooled number of false claims.
    """
    cfg = dict(cfg or {})
    seed = cfg.get("seed", 0)
    n_pilot = int(cfg.get("n_pilot", _DEFAULT_N_PILOT))
    max_items = int(cfg.get("max_items", _DEFAULT_MAX_ITEMS))
    n_sims = int(cfg.get("n_sims", _DEFAULT_N_SIMS))
    reps = int(reps)

    all_seasons = sorted(pd.unique(df["season"]).tolist())

    # Generating model, fitted once on every season present in ``df``.
    gen_variant = cfg.get("gen_variant", cfg.get("variant", "full"))
    m_gen = model.fit(df, all_seasons, variant=gen_variant)

    # Match metadata and side tables for the synthesiser.
    meta, sides = _build_meta_and_sides(df, squads, m_gen, all_seasons, cfg.get("seasons"))

    # Generating policy, fitted once on (a deterministic subsample of) the
    # decision points of the real data.
    gen_pts = points.decision_points(df)
    gen_pts_sub = _subsample_rows(
        gen_pts,
        max_items,
        make_seed(seed, "null_gen", 0, "", 0, 0, "policy_sub"),
    )
    gen_items = [
        points.context(df, squads, m_gen, row, all_seasons)
        for _, row in gen_pts_sub.iterrows()
    ]
    pol_gen = policy.fit_policy(
        m_gen,
        gen_items,
        seed=make_seed(seed, "null_gen", 0, "", 0, 0, "policy"),
        n_pilot=n_pilot,
        max_items=max_items,
    )

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    nulls: list[tuple[pd.Series, pd.Series]] = []
    for rep in range(reps):
        rep_dir = root / f"rep_{rep:02d}"
        rep_dir.mkdir(parents=True, exist_ok=True)
        done_path = rep_dir / "DONE"
        nonpos_path = rep_dir / "true_nonpos.csv"
        gains_path = rep_dir / "gains.csv"

        # Synthesis is deterministic in (cfg seed, rep), so re-running it on
        # resume reproduces exactly the dataframe the pipeline was given.
        df_rep = simulate.synthesize(
            m_gen,
            meta,
            sides,
            seed=make_seed(seed, f"null_{rep}", 0, "", 0, 0, "synth"),
        )
        flags = _match_flags(df_rep)

        if done_path.exists() and nonpos_path.exists() and gains_path.exists():
            # Completed replica: reload the cached artefacts, skip the work.
            gains_rep = pd.read_csv(
                gains_path, dtype={"match_id": str}, keep_default_na=False
            )
            true_nonpos = _align_true_nonpos(
                _load_true_nonpos(nonpos_path), gains_rep["match_id"]
            )
        else:
            rep_cfg = dict(cfg)
            rep_cfg["skip_gate_a"] = True
            rep_cfg["dataset"] = f"null_{rep}"
            pipeline.run(df_rep, squads, rep_cfg, rep_dir)

            gains_rep = pd.read_csv(
                gains_path, dtype={"match_id": str}, keep_default_na=False
            )
            true_nonpos = _true_nonpos(
                df_rep, squads, m_gen, pol_gen, all_seasons, seed, rep, n_sims, gains_rep
            )
            # Marker written last: DONE only appears once the artefacts exist.
            _atomic_write_csv(_nonpos_frame(true_nonpos), nonpos_path)
            _atomic_write_marker(done_path)

        nulls.append((flags, true_nonpos))

    flagged_nonpos, total_nonpos, total_flagged = _pooled_counts(nulls)
    null_rate = flagged_nonpos / total_nonpos if total_nonpos else 0.0
    false_claim_share = flagged_nonpos / total_flagged if total_flagged else 0.0

    return {
        "reps": reps,
        "nulls": nulls,
        "null_rate": float(null_rate),
        "false_claim_share": float(false_claim_share),
        "total_nonpos": int(total_nonpos),
        "flagged_nonpos": int(flagged_nonpos),
    }
