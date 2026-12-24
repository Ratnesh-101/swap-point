"""Tests for the S2-3 gap module: stuck batters vs new arrivals (STUDY2.md 5-6).

Every input is a tiny hand-built delivery table or a synthetic Cricsheet-style
JSON written to tmp_path. No real data anywhere; the whole file runs well under
30 seconds.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / 'src'):
    if (_p / 'gap.py').exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from swappoint import gap  # noqa: E402

COLS = ['match_id', 'season', 'over', 'striker', 'non_striker', 'runs_batter',
        'wides', 'is_wicket', 'player_out', 'runs_needed', 'legal_balls_left',
        'wickets_lost']


def ball(mid, over, striker, non_striker, runs=0, wide=0, wicket=0, out='',
         need=50, left=60, wk=2):
    return {'match_id': mid, 'season': '2023', 'over': over, 'striker': striker,
            'non_striker': non_striker, 'runs_batter': runs, 'wides': wide,
            'is_wicket': wicket, 'player_out': out, 'runs_needed': need,
            'legal_balls_left': left, 'wickets_lost': wk}


def frame(rows):
    return pd.DataFrame(rows, columns=COLS)


def warmup(mid, n=10, runs=0, wk=1):
    """`n` overs, one legal ball each; A faces every ball, N never does."""
    if isinstance(runs, int):
        runs = [runs] * n
    return [ball(mid, i + 1, 'A', 'N', runs=runs[i], need=60,
                 left=120 - 6 * (i + 1), wk=wk) for i in range(n)]


def unit_match(mid, stuck_run, new_run, w_stuck=2, w_new=3):
    """A faces 10 pre-balls for 0 runs, so at the first ball of over 11 he is a
    stuck state (10 balls faced, SR 0) whose window is that single ball.
    Newcomer N's first ever ball is the second ball of over 11; his window is
    that single ball. Both anchor rows share over 11 and band '<6'."""
    rows = warmup(mid)
    rows.append(ball(mid, 11, 'A', 'N', runs=stuck_run, need=50, left=60, wk=w_stuck))
    rows.append(ball(mid, 11, 'N', 'A', runs=new_run, need=50, left=59, wk=w_new))
    return rows


def one(frame_, mid):
    sel = frame_[frame_['match_id'] == mid]
    assert len(sel) == 1
    return sel.iloc[0]


def test_stuck_w_matches_arrivals_at_w_plus_one_not_w_minus_one():
    rows = warmup('M1')                                                    # A: 10 balls, 0 runs
    rows.append(ball('M1', 11, 'A', 'N', runs=1, need=50, left=60, wk=2))  # stuck state, w=2
    rows.append(ball('M1', 11, 'N', 'A', runs=2, wicket=1, out='N',
                     need=50, left=59, wk=3))                              # arrival at w+1
    rows.append(ball('M1', 11, 'N2', 'A', need=50, left=58, wk=1))         # arrival at w-1
    rows.append(ball('M1', 11, 'N3', 'A', need=50, left=57, wk=2))         # arrival at w
    df = frame(rows)

    stuck = gap.stuck_states(df)
    new = gap.arrivals(df)
    assert len(stuck) == 1
    assert stuck['batter'].iloc[0] == 'A' and stuck['wickets_lost'].iloc[0] == 2
    assert list(new['batter']) == ['N', 'N2', 'N3']
    assert list(new['wickets_lost']) == [3, 1, 2]

    # default: the stuck state with w=2 pairs with the w+1 arrival only
    m = gap.match(stuck, new)
    assert list(m) == [(11, '<6', 2)]
    s_lab, n_lab = m[(11, '<6', 2)]
    assert list(s_lab) == [0]
    assert list(n_lab) == [0]

    # same_wickets=True: the same stuck state pairs with the w arrival instead
    m_sw = gap.match(stuck, new, same_wickets=True)
    assert list(m_sw) == [(11, '<6', 2)]
    s_lab, n_lab = m_sw[(11, '<6', 2)]
    assert list(s_lab) == [0]
    assert list(n_lab) == [2]

    prices = np.array([1.5])
    res = gap.gap(stuck, new, prices)
    assert res['matched'] == 1 and res['total'] == 1 and res['n_new'] == 1
    assert res['G'] == pytest.approx(1.0)      # 2 (w+1 arrival) - 1 (stuck)
    res_sw = gap.gap(stuck, new, prices, same_wickets=True)
    assert res_sw['matched'] == 1
    assert res_sw['G'] == pytest.approx(-1.0)  # 0 (w arrival) - 1 (stuck)


def test_gap_known_G_P_and_share_repaid():
    rows = (unit_match('M1', stuck_run=1, new_run=4)
            + unit_match('M2', stuck_run=3, new_run=6)
            + unit_match('M3', stuck_run=100, new_run=50, w_new=4))
    df = frame(rows)
    stuck = gap.stuck_states(df)
    new = gap.arrivals(df)

    assert list(stuck['batter']) == ['A', 'A', 'A']
    assert list(stuck['wickets_lost']) == [2, 2, 2]
    assert list(stuck['window_runs']) == [1, 3, 100]
    assert list(stuck['window_balls']) == [1, 1, 1]
    assert list(new['window_runs']) == [4, 6, 50]
    assert list(new['window_balls']) == [1, 1, 1]
    assert list(new['wickets_lost']) == [3, 3, 4]

    prices = np.array([2.0, 4.0, np.nan])  # M3 is unpriced -> excluded everywhere
    res = gap.gap(stuck, new, prices)

    assert res['total'] == 2 and res['matched'] == 2  # NaN price drops M3's stuck state
    assert res['matched_share'] == pytest.approx(1.0)
    assert res['n_new'] == 2              # M3's arrival (w=4) sits in an unmatched cell
    assert res['stuck_mean'] == pytest.approx(2.0)   # (1 + 3) / 2
    assert res['new_mean'] == pytest.approx(5.0)     # (4 + 6) / 2
    assert res['G'] == pytest.approx(3.0)            # 5 - 2
    assert res['P'] == pytest.approx(3.0)            # (2 + 4) / 2, NaN skipped
    assert res['D'] == pytest.approx(0.0)            # G - P
    assert res['breakeven'] == pytest.approx(5.0)    # stuck_mean + P
    assert res['out_stuck'] == 0.0 and res['out_new'] == 0.0

    # share_repaid: for each stuck state the share of same-cell arrivals with
    # new_runs - stuck_runs >= price, averaged over stuck states:
    #   stuck 1 (price 2, runs 1): 4-1=3 and 6-1=5 are both >= 2 -> share 1.0
    #   stuck 2 (price 4, runs 3): 4-3=1 and 6-3=3 are both <  4 -> share 0.0
    assert res['share_repaid'] == pytest.approx(0.5)


def test_thresholds_ten_balls_and_strike_rate():
    rows = []
    # 9 balls faced at the over-11 over start -> below the 10-ball threshold
    rows += warmup('M1', n=9)
    rows.append(ball('M1', 11, 'A', 'N', need=50, left=60, wk=2))
    # 10 balls faced, 12 runs -> SR exactly 120 -> not stuck
    rows += warmup('M2', n=10, runs=[6, 6] + [0] * 8)
    rows.append(ball('M2', 11, 'A', 'N', need=50, left=60, wk=2))
    # 10 balls faced, 11 runs -> SR 110 -> stuck
    rows += warmup('M3', n=10, runs=[4] + [1] * 7 + [0, 0])
    rows.append(ball('M3', 11, 'A', 'N', need=50, left=60, wk=2))
    df = frame(rows)

    stuck = gap.stuck_states(df)
    assert list(stuck['match_id']) == ['M3']
    assert stuck['batter'].iloc[0] == 'A'
    assert stuck['window_balls'].iloc[0] == 1  # A faces the over-11 ball, innings ends


def test_windows_twelve_balls_dismissal_and_wides():
    rows = []
    # W1: stuck window = next 12 balls *faced*; wides neither count nor score
    rows += warmup('W1')
    for i in range(24):
        if i % 2 == 0:
            rows.append(ball('W1', 11, 'A', 'N', runs=1, need=50, left=60, wk=2))
        else:
            rows.append(ball('W1', 11, 'A', 'N', runs=5, wide=1, need=50, left=60, wk=2))
    # W2: window stops at the dismissal, whose runs are included
    rows += warmup('W2')
    for i, r in enumerate([1, 2, 0, 1, 3]):
        rows.append(ball('W2', 11, 'A', 'N', runs=r, need=50, left=60, wk=2,
                         wicket=1 if i == 4 else 0, out='A' if i == 4 else ''))
    # W3: an arrival's window is also 12 balls faced with wides ignored
    rows += warmup('W3')
    rows.append(ball('W3', 11, 'A', 'N', need=50, left=60, wk=2))          # over start: A stuck
    rows.append(ball('W3', 11, 'N', 'A', runs=1, need=50, left=59, wk=3))  # N's first ball
    rows.append(ball('W3', 11, 'N', 'A', runs=5, wide=1, need=50, left=59, wk=3))
    for _ in range(12):
        rows.append(ball('W3', 11, 'N', 'A', runs=1, need=50, left=59, wk=3))
    # W4: stuck non-striker run out without facing -> zero-ball window kept, out=1
    rows += warmup('W4')
    rows.append(ball('W4', 11, 'N', 'A', wicket=1, out='A', need=50, left=60, wk=3))
    # W5: stuck non-striker never faces again and is not out -> window dropped
    rows += warmup('W5')
    rows.append(ball('W5', 11, 'N', 'A', need=50, left=60, wk=3))
    df = frame(rows)

    stuck = gap.stuck_states(df)
    new = gap.arrivals(df)
    assert list(stuck['match_id']) == ['W1', 'W2', 'W3', 'W4']
    assert list(new['match_id']) == ['W3', 'W4', 'W5']

    w1 = one(stuck, 'W1')  # 12 faced balls among 24 deliveries; wide balls and runs ignored
    assert (w1['window_balls'], w1['window_runs'], w1['window_out']) == (12, 12, 0)
    w2 = one(stuck, 'W2')  # dismissed on the 5th window ball: 5 balls, 7 runs, out
    assert (w2['window_balls'], w2['window_runs'], w2['window_out']) == (5, 7, 1)
    w3 = one(stuck, 'W3')
    assert (w3['window_balls'], w3['window_runs'], w3['window_out']) == (1, 0, 0)
    w4 = one(stuck, 'W4')  # run out without facing: kept only because the batter was out
    assert (w4['window_balls'], w4['window_runs'], w4['window_out']) == (0, 0, 1)

    n3 = one(new, 'W3')    # 12 faced balls among 14 deliveries (arrival + wide + 12)
    assert (n3['window_balls'], n3['window_runs'], n3['window_out']) == (12, 12, 0)
    n4 = one(new, 'W4')
    assert (n4['window_balls'], n4['window_runs'], n4['window_out']) == (1, 0, 0)
    n5 = one(new, 'W5')
    assert (n5['window_balls'], n5['window_runs'], n5['window_out']) == (1, 0, 0)


def test_bootstrap_breakeven_interval():
    df = frame(unit_match('M1', stuck_run=1, new_run=4)
               + unit_match('M2', stuck_run=3, new_run=6))
    stuck = gap.stuck_states(df)
    new = gap.arrivals(df)
    prices = np.array([2.0, 4.0])

    res = gap.bootstrap(stuck, new, [prices], n=300, seed=11)
    assert set(res) == {'G', 'P', 'D', 'stuck_mean', 'new_mean', 'breakeven'}
    # every whole-match resample keeps G = 3 (1->4 and 3->6 both gain 3)
    assert res['G'] == pytest.approx((3.0, 3.0))
    assert res['P'] == pytest.approx((2.0, 4.0))
    lo, hi = res['breakeven']
    assert np.isfinite(lo) and np.isfinite(hi) and lo <= hi
    # resample breakevens are stuck_mean + P in {3, 5, 7}; the point estimate is 5
    assert lo == pytest.approx(3.0, abs=1e-9)
    assert hi == pytest.approx(7.0, abs=1e-9)
    assert lo <= 5.0 <= hi


def test_placebo_mean_near_zero():
    df = frame(unit_match('M1', stuck_run=1, new_run=4)
               + unit_match('M2', stuck_run=3, new_run=6))
    stuck = gap.stuck_states(df)
    new = gap.arrivals(df)

    res = gap.placebo(stuck, new, n=2000, seed=5)
    assert set(res) == {'mean', 'p5', 'p95', 'pass'}
    assert res['pass'] is True
    assert abs(res['mean']) <= 0.25
    assert res['p5'] <= 0.0 <= res['p95']


def test_verdict_A_B_C():
    assert gap.verdict(-2.0, -0.1) == 'A'  # whole interval below 0
    assert gap.verdict(0.1, 2.0) == 'B'    # whole interval above 0
    assert gap.verdict(-1.0, 1.0) == 'C'   # straddles 0
    assert gap.verdict(-1.0, 0.0) == 'C'   # d_high == 0 is not < 0
    assert gap.verdict(0.0, 1.0) == 'C'    # d_low == 0 is not > 0


def test_retired_out_cricsheet(tmp_path):
    raw = {
        'info': {'dates': ['2023-04-02', '2023-04-03'], 'teams': ['Alpha', 'Beta']},
        'innings': [
            {'team': 'Alpha', 'overs': [
                {'over': 0, 'deliveries': [
                    {'batter': 'B1', 'non_striker': 'B2',
                     'runs': {'batter': 1, 'extras': 0, 'total': 1}, 'wickets': []},
                    {'batter': 'B1', 'non_striker': 'B2',
                     'runs': {'batter': 0, 'extras': 1, 'total': 2},
                     'extras': {'wides': 1}, 'wickets': []},
                    {'batter': 'B1', 'non_striker': 'B2',
                     'runs': {'batter': 4, 'extras': 0, 'total': 4}, 'wickets': []},
                    {'batter': 'B1', 'non_striker': 'B2',
                     'runs': {'batter': 0, 'extras': 0, 'total': 0},
                     'wickets': [{'kind': 'retired out', 'player_out': 'B1'}]},
                ]},
                {'over': 1, 'deliveries': [
                    {'batter': 'B3', 'non_striker': 'B2',
                     'runs': {'batter': 0, 'extras': 0, 'total': 0},
                     'wickets': [{'kind': 'caught', 'player_out': 'B3'}]},
                ]},
            ]},
            {'team': 'Beta', 'overs': [
                {'over': 0, 'deliveries': [
                    {'batter': 'B9', 'non_striker': 'B8',
                     'runs': {'batter': 3, 'extras': 0, 'total': 3}, 'wickets': []},
                    {'batter': 'B9', 'non_striker': 'B8',
                     'runs': {'batter': 0, 'extras': 0, 'total': 0},
                     'wickets': [{'kind': 'retired out', 'player_out': 'B9'}]},
                ]},
            ]},
            {'team': 'Alpha', 'super_over': True, 'overs': [
                {'over': 0, 'deliveries': [
                    {'batter': 'BX', 'non_striker': 'BY',
                     'runs': {'batter': 6, 'extras': 0, 'total': 6},
                     'wickets': [{'kind': 'retired out', 'player_out': 'BX'}]},
                ]},
            ]},
        ],
    }
    (tmp_path / 'ret1.json').write_text(json.dumps(raw), encoding='utf-8')
    (tmp_path / 'notes.txt').write_text('not a match file', encoding='utf-8')

    rows = gap.retired_out(tmp_path)
    assert rows == [
        {'match_id': 'ret1', 'date': '2023-04-02', 'innings': 1, 'over': 1,
         'batter': 'B1', 'runs': 5, 'balls': 3, 'teams': ['Alpha', 'Beta']},
        {'match_id': 'ret1', 'date': '2023-04-02', 'innings': 2, 'over': 1,
         'batter': 'B9', 'runs': 3, 'balls': 2, 'teams': ['Alpha', 'Beta']},
    ]
