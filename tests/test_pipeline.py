"""Fast, self-contained end-to-end tests for swappoint.pipeline.run / swappoint.run.

Synthetic data only: 2 seasons (2021, 2022), 4 chases of 20 overs x 6 legal
balls (480 deliveries).  Exactly one match ('M3', season 2022) contains a
qualifying decision point, at the start of over 12; every other over start is
deliberately non-qualifying (both set batters bat at ~SR 200).  All pipeline
output goes to pytest's tmp_path; the repo's data/ directory is never touched.
"""

import argparse
from pathlib import Path, PurePath

import numpy as np
import pandas as pd
import pytest

from swappoint import pipeline
from swappoint.run import FULL_OUT, QUICK_OUT, build_cfg

# ---------------------------------------------------------------------------
# Synthetic data construction
# ---------------------------------------------------------------------------

TOTAL_OVERS = 20
BALLS_PER_OVER = 6
TOTAL_LEGAL_BALLS = TOTAL_OVERS * BALLS_PER_OVER  # 120

SEED = 12345
TARGET_MATCH = 'M3'   # season 2022, holds the qualifying decision point
POINT_OVER = 12       # start-of-over decision point under test

DELIVERY_COLS = [
    'match_id', 'date', 'season', 'venue', 'batting_team', 'bowling_team',
    'over', 'ball_seq', 'striker', 'non_striker', 'bowler',
    'runs_batter', 'runs_extras', 'runs_total', 'wides', 'noballs', 'byes',
    'legbyes', 'penalty', 'legal',
    'wicket_type', 'player_out', 'is_wicket',
    'target', 'runs_needed', 'legal_balls_left', 'wickets_lost',
    'batter_runs', 'batter_balls', 'next_batter',
]

SQUAD_COLS = [
    'match_id', 'team', 'player',
    'sub_innings', 'sub_over', 'sub_ball',
    'out_innings', 'out_over', 'out_ball',
]

GAIN_COLS = ['p_swap', 'p_keep', 'p_never', 'gain', 'gain_never', 'se', 'p5']

POINT_STATE_COLS = [
    'striker', 'target', 'runs_needed', 'legal_balls_left',
    'wickets_lost', 'batter_runs', 'batter_balls',
]


def _quiet_over(p1, p2, runs=2):
    """First 3 balls to p1, last 3 to p2; both score `runs` per ball (SR 200)."""
    return [(p1, runs, '', '')] * 3 + [(p2, runs, '', '')] * 3


def _quiet_plan(p1, p2):
    """20 overs, no wickets; both set batters are always at/above SR 200 at
    every over start, so no decision point in 11..19 ever qualifies."""
    return {over: _quiet_over(p1, p2) for over in range(1, TOTAL_OVERS + 1)}


def _target_plan():
    """Plan for the season-2022 chase with exactly one qualifying point.

    Alpha-01 faces balls 1-3 of every over: 2 runs/ball in overs 1-6, then
    0 runs/ball in overs 7-11.
      - start of over 11: 30 balls, 36 runs -> SR 120.0, not < 120: no point
      - start of over 12: 33 balls, 36 runs -> SR 109.1 < 120 and >= 10 balls,
        0 wickets down, replacements available: point qualifies
    From over 12 on, Alpha-01 scores 2 runs/ball again and Alpha-02 is always
    at SR 200, so no later over start qualifies either.
    """
    a1, a2 = 'Alpha-01', 'Alpha-02'
    plan = {}
    for over in range(1, 7):
        plan[over] = _quiet_over(a1, a2)
    for over in range(7, 12):
        plan[over] = [(a1, 0, '', '')] * 3 + [(a2, 2, '', '')] * 3
    plan[POINT_OVER] = [
        (a1, 6, '', ''), (a1, 0, '', ''), (a1, 2, '', ''),
        (a2, 2, '', ''), (a2, 2, '', ''), (a2, 2, '', ''),
    ]
    for over in range(13, TOTAL_OVERS + 1):
        plan[over] = _quiet_over(a1, a2)
    return plan


def _target_plan_mod():
    """Altered twin of _target_plan: identical overs 1-11, every delivery from
    over 12 onward changed.

    Over 12: Alpha-01 scores 1/1/6 instead of 6/0/2 (same over total, different
    per-ball outcomes); Alpha-02 is caught; Alpha-03 replaces him mid-over.
    Over 16: Alpha-03 is bowled; Alpha-04 replaces him.  runs_needed,
    wickets_lost and the per-batter run/ball states for all later overs are
    recomputed by the builder.  The pre-over-12 block stays bit-identical and
    the BEFORE-delivery state columns of over-12 ball 1 match the base plan.
    """
    a1, a2, a3, a4 = 'Alpha-01', 'Alpha-02', 'Alpha-03', 'Alpha-04'
    plan = {}
    for over in range(1, 7):
        plan[over] = _quiet_over(a1, a2)
    for over in range(7, 12):
        plan[over] = [(a1, 0, '', '')] * 3 + [(a2, 2, '', '')] * 3
    plan[POINT_OVER] = [
        (a1, 1, '', ''), (a1, 1, '', ''), (a1, 6, '', ''),
        (a2, 0, 'caught', a2),
        (a3, 1, '', ''), (a3, 1, '', ''),
    ]
    for over in range(13, 16):
        plan[over] = _quiet_over(a1, a3)
    plan[16] = [
        (a1, 2, '', ''), (a1, 2, '', ''), (a1, 2, '', ''),
        (a3, 2, '', ''), (a3, 2, '', ''), (a3, 0, 'bowled', a3),
    ]
    for over in range(17, TOTAL_OVERS + 1):
        plan[over] = _quiet_over(a1, a4)
    return plan


def _build_match(match_id, season, date, venue, bat, bowl, target, plan):
    """Turn a per-ball plan into a schema-complete second-innings DataFrame.

    plan maps over -> 6 tuples (striker, runs_batter, wicket_type, player_out).
    All state columns are derived here so they are internally consistent.
    """
    order = [f'{bat}-{i:02d}' for i in range(1, 12)]
    crease = [order[0], order[1]]
    next_in = 2
    stats = {name: [0, 0] for name in order}  # player -> [runs, balls]
    rows = []
    runs = 0
    wkts = 0
    legal_balls = 0
    for over in range(1, TOTAL_OVERS + 1):
        balls = plan[over]
        assert len(balls) == BALLS_PER_OVER, f'{match_id}: over {over} needs 6 balls'
        for ball_seq, (striker, runs_batter, wtype, pout) in enumerate(balls, start=1):
            assert striker in crease, f'{match_id}: {striker} not at crease (over {over})'
            if wtype:
                assert pout == striker, f'{match_id}: only striker dismissals supported'
            non_striker = crease[0] if striker == crease[1] else crease[1]
            bat_runs, bat_balls = stats[striker]
            rows.append({
                'match_id': match_id,
                'date': date,
                'season': season,
                'venue': venue,
                'batting_team': bat,
                'bowling_team': bowl,
                'over': over,
                'ball_seq': ball_seq,
                'striker': striker,
                'non_striker': non_striker,
                'bowler': f'{bowl}-01',
                'runs_batter': runs_batter,
                'runs_extras': 0,
                'runs_total': runs_batter,
                'wides': 0,
                'noballs': 0,
                'byes': 0,
                'legbyes': 0,
                'penalty': 0,
                'legal': True,
                'wicket_type': wtype,
                'player_out': pout,
                'is_wicket': bool(wtype),
                'target': target,
                'runs_needed': target - runs,                         # state BEFORE delivery
                'legal_balls_left': TOTAL_LEGAL_BALLS - legal_balls,  # state BEFORE delivery
                'wickets_lost': wkts,                                 # state BEFORE delivery
                'batter_runs': bat_runs,                              # striker state BEFORE delivery
                'batter_balls': bat_balls,                            # striker state BEFORE delivery
                'next_batter': '',
            })
            runs += runs_batter
            legal_balls += 1
            stats[striker][0] += runs_batter
            stats[striker][1] += 1
            if wtype:
                wkts += 1
                assert next_in < len(order), f'{match_id}: batting order exhausted'
                incoming = order[next_in]
                next_in += 1
                rows[-1]['next_batter'] = incoming
                crease[crease.index(striker)] = incoming
    frame = pd.DataFrame(rows, columns=DELIVERY_COLS)
    assert (frame['runs_needed'] > 0).all(), f'{match_id}: chase must stay alive'
    return frame


def _build_dataset(target_plan):
    """2 seasons x 2 matches; only TARGET_MATCH (season 2022) is scripted."""
    return pd.concat(
        [
            _build_match('M1', 2021, '2021-04-10', 'Stadium A',
                         'Alpha', 'Beta', 250, _quiet_plan('Alpha-01', 'Alpha-02')),
            _build_match('M2', 2021, '2021-04-12', 'Stadium B',
                         'Gamma', 'Delta', 250, _quiet_plan('Gamma-01', 'Gamma-02')),
            _build_match(TARGET_MATCH, 2022, '2022-04-10', 'Stadium A',
                         'Alpha', 'Beta', 220, target_plan),
            _build_match('M4', 2022, '2022-04-12', 'Stadium B',
                         'Gamma', 'Delta', 250, _quiet_plan('Gamma-01', 'Gamma-02')),
        ],
        ignore_index=True,
    )


def _build_squads():
    """11 starting-XI players per team per match (sub/out columns all NaN),
    so unused batters always exist as replacement candidates."""
    rows = []
    for match_id, teams in [
        ('M1', ('Alpha', 'Beta')),
        ('M2', ('Gamma', 'Delta')),
        (TARGET_MATCH, ('Alpha', 'Beta')),
        ('M4', ('Gamma', 'Delta')),
    ]:
        for team in teams:
            for i in range(1, 12):
                rows.append({
                    'match_id': match_id,
                    'team': team,
                    'player': f'{team}-{i:02d}',
                    'sub_innings': np.nan,
                    'sub_over': np.nan,
                    'sub_ball': np.nan,
                    'out_innings': np.nan,
                    'out_over': np.nan,
                    'out_ball': np.nan,
                })
    return pd.DataFrame(rows, columns=SQUAD_COLS)


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def _make_cfg(**overrides):
    """Small, fast pipeline cfg; a fresh dict per call so runs never share one."""
    cfg = {
        'seed': SEED,
        'n_sims': 20,
        'boot': 2,
        'boot_sims': 10,
        'n_pilot': 5,
        'max_items': 10,
        'jobs': 1,
        'skip_gate_a': True,
        'quick': False,
    }
    cfg.update(overrides)
    return cfg


def _has_gate_stamp(out_dir):
    """True if any entry under out_dir carries the 'NOT A GATE RESULT' stamp,
    either in its name or in its text content."""
    root = Path(out_dir)
    if not root.is_dir():
        return False
    for path in sorted(root.rglob('*')):
        if 'NOT A GATE RESULT' in path.name:
            return True
        if path.is_file():
            try:
                text = path.read_text(errors='ignore')
            except OSError:
                continue
            if 'NOT A GATE RESULT' in text:
                return True
    return False


def _point_row(gains, match_id, over):
    """The single gains.csv row for a decision point, reduced to GAIN_COLS."""
    sel = gains[(gains['match_id'] == match_id) & (gains['over'] == over)]
    assert len(sel) == 1, (
        f'expected exactly 1 gains row for {(match_id, over)}, found {len(sel)}'
    )
    return sel[GAIN_COLS].reset_index(drop=True)


@pytest.fixture()
def deliveries():
    return _build_dataset(_target_plan())


@pytest.fixture()
def deliveries_mod():
    return _build_dataset(_target_plan_mod())


@pytest.fixture()
def squads():
    return _build_squads()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_same_seed_gives_identical_gains(tmp_path, deliveries, squads):
    out1 = tmp_path / 'run1'
    out2 = tmp_path / 'run2'
    pipeline.run(deliveries.copy(), squads.copy(), cfg=_make_cfg(), out_dir=out1)
    pipeline.run(deliveries.copy(), squads.copy(), cfg=_make_cfg(), out_dir=out2)

    file1 = out1 / 'gains.csv'
    file2 = out2 / 'gains.csv'
    assert file1.is_file(), 'gains.csv missing from run1'
    assert file2.is_file(), 'gains.csv missing from run2'

    assert file1.read_text() == file2.read_text()
    gains1 = pd.read_csv(file1)
    gains2 = pd.read_csv(file2)
    assert not gains1.empty
    pd.testing.assert_frame_equal(gains1, gains2)
    # sanity: the engineered decision point really was processed
    _point_row(gains1, TARGET_MATCH, POINT_OVER)


def test_no_future_leakage_at_or_after_point_over(tmp_path, deliveries, deliveries_mod, squads):
    base = deliveries
    mod = deliveries_mod

    # construction sanity: identical before the point over, altered from it on
    in_base = base['match_id'] == TARGET_MATCH
    in_mod = mod['match_id'] == TARGET_MATCH
    pre = base[in_base & (base['over'] < POINT_OVER)].reset_index(drop=True)
    pre_mod = mod[in_mod & (mod['over'] < POINT_OVER)].reset_index(drop=True)
    pd.testing.assert_frame_equal(pre, pre_mod)
    post = base[in_base & (base['over'] >= POINT_OVER)].reset_index(drop=True)
    post_mod = mod[in_mod & (mod['over'] >= POINT_OVER)].reset_index(drop=True)
    assert not post.equals(post_mod), 'deliveries from the point over onward must differ'

    # the decision point qualifies, and its BEFORE-delivery state is untouched
    first = base[in_base & (base['over'] == POINT_OVER) & (base['ball_seq'] == 1)]
    first_mod = mod[in_mod & (mod['over'] == POINT_OVER) & (mod['ball_seq'] == 1)]
    pd.testing.assert_frame_equal(
        first[POINT_STATE_COLS].reset_index(drop=True),
        first_mod[POINT_STATE_COLS].reset_index(drop=True),
    )
    state = first[POINT_STATE_COLS].iloc[0]
    assert state['wickets_lost'] <= 8
    assert state['batter_balls'] >= 10
    assert 100 * state['batter_runs'] < 120 * state['batter_balls']

    out_base = tmp_path / 'base'
    out_mod = tmp_path / 'mod'
    pipeline.run(base.copy(), squads.copy(), cfg=_make_cfg(), out_dir=out_base)
    pipeline.run(mod.copy(), squads.copy(), cfg=_make_cfg(), out_dir=out_mod)

    row_base = _point_row(pd.read_csv(out_base / 'gains.csv'), TARGET_MATCH, POINT_OVER)
    row_mod = _point_row(pd.read_csv(out_mod / 'gains.csv'), TARGET_MATCH, POINT_OVER)
    pd.testing.assert_frame_equal(
        row_base, row_mod, check_exact=False, rtol=1e-12, atol=1e-12
    )


def test_quick_and_full_never_share_directory(tmp_path, deliveries, squads):
    quick = PurePath(str(QUICK_OUT))
    full = PurePath(str(FULL_OUT))
    assert quick != full
    assert full not in quick.parents
    assert quick not in full.parents

    base_quick, cfg_quick, reps_quick = build_cfg(argparse.Namespace(quick=True, jobs=1))
    assert base_quick == QUICK_OUT
    assert cfg_quick['quick'] is True

    base_full, cfg_full, reps_full = build_cfg(argparse.Namespace(quick=False, jobs=1))
    assert base_full == FULL_OUT
    assert cfg_full['quick'] is False

    out_quick = tmp_path / 'q'
    pipeline.run(deliveries.copy(), squads.copy(), cfg=_make_cfg(quick=True), out_dir=out_quick)
    assert _has_gate_stamp(out_quick), 'quick run must leave a NOT A GATE RESULT stamp'

    out_full = tmp_path / 'full'
    pipeline.run(deliveries.copy(), squads.copy(), cfg=_make_cfg(quick=False), out_dir=out_full)
    assert not _has_gate_stamp(out_full), 'full run must not leave a NOT A GATE RESULT stamp'
