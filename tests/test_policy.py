import copy

import numpy as np
import pytest

from swappoint import policy, simulate
from tests.stubs import make_ctx, make_point, placebo_model, role_based_model


def _same(a, b):
    if isinstance(a, dict):
        return set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _ctx(eff):
    return make_ctx(['p0', 'p1', 'p2', 'p3'], batter_eff=eff, order=[2, 3])


def test_placebo_exact_zero_gain():
    m = placebo_model()
    ctx = _ctx([[0, 0], [0, 0], [0, 0], [0, 0]])
    pt = make_point(wkts=2, p_runs=[0, 0, 0, 0], p_balls=[12, 5, 0, 0])
    res = policy.values(m, None, ctx, pt, n_sims=64, seed=0)
    assert res['gain'] == 0.0
    assert res['gain_never'] == 0.0


def test_role_based_swap_value():
    m = role_based_model()
    ctx = _ctx([[0, 0], [0, 0], [1, 0], [1, 0]])

    pt_a = make_point(over=19, runs_needed=6, balls_left=12, wkts=2, slow_slot=0,
                      p_runs=[0, 0, 0, 0], p_balls=[12, 5, 0, 0])
    res_a = policy.values(m, None, ctx, pt_a, n_sims=64, seed=0)
    assert res_a['p_swap'] == 1.0
    assert res_a['p_keep'] == 0.0
    assert res_a['gain'] == 1.0

    pt_b = make_point(over=19, runs_needed=6, balls_left=12, wkts=2, slow_slot=1,
                      p_runs=[0, 0, 0, 0], p_balls=[5, 12, 0, 0])
    pol = policy.fit_policy(m, [(ctx, pt_b)], seed=1, n_pilot=50)
    res_b = policy.values(m, pol, ctx, pt_b, n_sims=64, seed=0)
    assert res_b['p_swap'] == 1.0
    assert res_b['p_keep'] == 1.0
    assert res_b['gain'] == 0.0


@pytest.mark.parametrize('r0,r1,b0,b1,wkts,expected', [
    pytest.param(2, 4, 12, 12, 2, 0, id='striker-lower-sr'),
    pytest.param(4, 2, 12, 12, 2, 1, id='non-striker-lower-sr'),
    pytest.param(4, 2, 12, 6, 2, 0, id='tie-sr-striker-more-balls'),
    pytest.param(2, 4, 6, 12, 2, 1, id='tie-sr-non-striker-more-balls'),
    pytest.param(3, 3, 12, 12, 2, 0, id='full-tie-striker'),
    pytest.param(0, 0, 0, 0, 2, -1, id='neither-qualifies'),
    pytest.param(2, 4, 12, 12, 9, -1, id='wkts-over-8'),
])
def test_eligible_slot(r0, r1, b0, b1, wkts, expected):
    pt = make_point(wkts=wkts, p_runs=[r0, r1, 0, 0], p_balls=[b0, b1, 0, 0])
    state = simulate.init_state(pt, 1)
    out = policy.eligible_slot(state)
    assert out.shape == (1,)
    assert int(out[0]) == expected


def test_policy_none_matches_never():
    m = role_based_model()
    ctx = _ctx([[0, 0], [0, 0], [1, 0], [1, 0]])
    pt = make_point(slow_slot=0, p_runs=[0, 0, 0, 0], p_balls=[12, 5, 0, 0])
    res = policy.values(m, None, ctx, pt, n_sims=64, seed=0)
    assert res['p_keep'] == res['p_never']
    assert res['keep_minus_never'] == 0.0


def test_decide_hard_gates():
    m = role_based_model()
    ctx = _ctx([[0, 0], [0, 0], [1, 0], [1, 0]])
    pt = make_point(p_runs=[0, 0, 0, 0], p_balls=[12, 5, 0, 0])
    pol = policy.fit_policy(m, [(ctx, pt)], seed=0, n_pilot=10)
    n = 3
    match_eff = np.zeros((n, 2))

    # gate: next_ptr >= len(order)
    state = simulate.init_state(pt, n)
    state['next_ptr'][:] = len(ctx['order'])
    out = pol.decide(ctx, pt, state, match_eff)
    assert out.shape == (n,)
    assert out.dtype == bool
    assert not out.any()

    # gate: wkts > 8
    pt_wkts = make_point(wkts=9, p_runs=[0, 0, 0, 0], p_balls=[12, 5, 0, 0])
    out = pol.decide(ctx, pt_wkts, simulate.init_state(pt_wkts, n), match_eff)
    assert not out.any()

    # gate: eligible_slot < 0
    pt_stuck = make_point(p_runs=[0, 0, 0, 0], p_balls=[0, 0, 0, 0])
    out = pol.decide(ctx, pt_stuck, simulate.init_state(pt_stuck, n), match_eff)
    assert not out.any()


def test_fit_policy_edge_cases_and_single_sim_values():
    m = role_based_model()
    ctx = _ctx([[0, 0], [0, 0], [1, 0], [1, 0]])
    pt = make_point(p_runs=[0, 0, 0, 0], p_balls=[12, 5, 0, 0])

    assert isinstance(policy.fit_policy(m, [(ctx, pt)], seed=0, n_pilot=0), policy.Policy)
    assert isinstance(policy.fit_policy(m, [], seed=0, n_pilot=0), policy.Policy)

    res = policy.values(m, None, ctx, pt, n_sims=1, seed=0)
    assert res['se'] == 0.0


def test_point_and_state_immutability():
    m = role_based_model()
    ctx = _ctx([[0, 0], [0, 0], [1, 0], [1, 0]])
    pt = make_point(p_runs=[0, 0, 0, 0], p_balls=[12, 5, 0, 0])
    pol = policy.fit_policy(m, [(ctx, pt)], seed=0, n_pilot=10)

    pt_snap = copy.deepcopy(pt)
    state = simulate.init_state(pt, 4)
    state_snap = copy.deepcopy(state)

    policy.values(m, pol, ctx, pt, n_sims=8, seed=0)
    pol.decide(ctx, pt, state, np.zeros((4, 2)))

    assert _same(pt, pt_snap)
    assert _same(state, state_snap)