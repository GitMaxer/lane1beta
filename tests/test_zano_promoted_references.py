"""Promotion gates: pure ZANO operators, never a new active organism policy."""
from fractions import Fraction
from itertools import product
import math
import random

import pytest

from ziwago.core.predictive_plasticity_budget import allocate, reserve
from ziwago.chemistry.receptor_kinetics import occupancy


def test_original_priority_forecast_and_full_cases():
    assert allocate([1., -1.], [1., 2.], .1, 0.) == ((0., -1.), .1)
    assert allocate([1.], [1.], .2, 1.) == ((0.,), 0.)
    assert allocate([1.], [0.], 1., 0.) == ((0.,), 0.)
    d, charge = allocate([.2, -.3], [1., 1.], 1., 0.)
    assert d == (.2, -.3)
    assert charge == pytest.approx(.05)
    assert reserve(0., 1., .2) == .2
    assert reserve(.8, .2, 0.) == .8
    assert reserve(.8, .2, 1.) == .2
    assert allocate([], [], 1., 0.) == ((), 0.)
    assert allocate([1., 1.], [2., 2.], .1, 0.) == ((1., 0.), .1)


@pytest.mark.parametrize("delta,utility,energy,forecast,cost,rf", [
    ([1.], [], 1., 0., .1, .5),
    ([math.nan], [1.], 1., 0., .1, .5),
    ([2.1], [1.], 1., 0., .1, .5),
    ([True], [1.], 1., 0., .1, .5),
    ([1.], [-1.], 1., 0., .1, .5),
    ([1.], [math.inf], 1., 0., .1, .5),
    ([1.], [1.], math.nan, 0., .1, .5),
    ([1.], [1.], 1., -1., .1, .5),
    ([1.], [1.], 1., 0., 0., .5),
    ([1.], [1.], 1., 0., .1, 2.),
    ([1.], [1.], 1., 0., "0.1", .5),
])
def test_bad_proposals_fail(delta, utility, energy, forecast, cost, rf):
    with pytest.raises(ValueError):
        allocate(delta, utility, energy, forecast, cost, rf)


def _assert_conservation(d, u, e, f, c, r):
    before = (list(d), list(u))
    actual, charge = allocate(d, u, e, f, c, r)
    assert before == (d, u)
    exact = Fraction(c)*sum((Fraction(abs(x)) for x in actual), Fraction(0))
    budget = max(Fraction(0), Fraction(e)-Fraction(r)*Fraction(f))
    assert exact <= budget
    assert charge == float(exact)
    assert all(abs(a) <= abs(b) and a*b >= 0 for a, b in zip(actual, d))
    assert all(a == 0 for a, utility in zip(actual, u) if utility == 0)
    return actual


def test_random_exact_cost_conservation_and_determinism():
    rng = random.Random(18)
    for _ in range(1000):
        n = rng.randrange(1, 21)
        d = [rng.uniform(-2, 2) for _ in range(n)]
        u = [rng.random() for _ in range(n)]
        e, f, c, r = rng.random(), rng.random(), rng.uniform(.001, 2), rng.random()
        actual = _assert_conservation(d, u, e, f, c, r)
        assert allocate(d, u, e, f, c, r)[0] == actual


def test_extreme_costs_budget_and_rounding():
    tiny = math.nextafter(0., 1.)
    for c, e in [(tiny, tiny), (tiny, 1.), (1.7e308, tiny), (1.7e308, 1.), (.1, tiny)]:
        _assert_conservation([1., -.3], [1., 2.], e, 0., c, 0.)


def test_fractional_knapsack_against_independent_vertex_enumeration():
    rng = random.Random(179)
    # Vertices of a box intersected by one cost constraint have at most
    # one partial coordinate. Enumerate rather than reuse greedy ranking.
    for _ in range(100):
        d = [rng.uniform(.01, 1.) for _ in range(4)]
        u = [rng.uniform(.01, 1.) for _ in d]
        e = rng.uniform(.01, 1.)
        cap = e/.2
        expected = 0.
        for i in range(len(d)):
            others = [j for j in range(len(d)) if j != i]
            for flags in product((False, True), repeat=len(others)):
                x = [0.] * len(d)
                for j, flag in zip(others, flags):
                    if flag:
                        x[j] = d[j]
                rem = cap - sum(x)
                if rem < 0.:
                    continue
                x[i] = min(rem, d[i])
                expected = max(expected, sum(xj*uj for xj, uj in zip(x, u)))
        got, _ = allocate(d, u, e, 0., .2)
        assert sum(xj*uj for xj, uj in zip(got, u)) == pytest.approx(expected, abs=1e-14)


def test_receptor_equilibrium_intervention_and_decay():
    assert occupancy(.3, 0., 3., 0., 10.) == .3
    assert occupancy(.3, 4., 1., .2, 0.) == .3
    assert occupancy(0., 2., 1., 1., 1.) > occupancy(0., 0., 1., 1., 1.)
    assert occupancy(.8, 0., 1., 2., 2.) == pytest.approx(.8*math.exp(-4.))
    assert occupancy(0., 2., .3, .2, 1e300) == pytest.approx(.75)


def test_receptor_semigroup_and_analytic_solution():
    rng = random.Random(17)
    for _ in range(500):
        b, c, on, off, t, s = [rng.random() for _ in range(6)]
        rate = on*c+off
        eq = on*c/rate
        direct = occupancy(b, c, on, off, t+s)
        split = occupancy(occupancy(b, c, on, off, t), c, on, off, s)
        assert 0. <= direct <= 1.
        assert direct == pytest.approx(eq+(b-eq)*math.exp(-rate*(t+s)), abs=2e-15)
        assert direct == pytest.approx(split, abs=2e-15)


@pytest.mark.parametrize("args", [
    (1.1, 1., 1., 1., 1.),
    (.1, -1., 1., 1., 1.),
    (.1, 1., math.inf, 1., 1.),
    (.1, 1., 1., 1., -1.),
    (.1, 1.7e308, 1.7e308, 1., 1.),
    (True, 1., 1., 1., 1.),
])
def test_receptor_invalid(args):
    with pytest.raises(ValueError):
        occupancy(*args)


def test_explicit_shadow_plan_from_native_chemistry_is_state_neutral():
    from test_v19_spiking_language import tiny_core
    from ziwago.organism.trainer_handoff import data_sha256
    import torch

    torch.manual_seed(17)
    core = tiny_core()
    core.enable_integrated_organism()
    core.learning_enabled = False
    core.life.learning_enabled = False
    core.life.tick(core, torch.ones(64)*.3, route_lock_ids=[0, 1])
    before = data_sha256(core.export_runtime_state())
    energy = core.chemistry.zone_atp.detach().cpu().tolist()
    loads = core.chemistry.zone_load.detach().cpu().tolist()
    # Synthetic proposals, actual normalized ATP and bounded load observation.
    # No claim of native utility/learning; no budget is applied to weights.
    for e, load in zip(energy, loads):
        forecast = reserve(0., min(1., max(0., load)))
        allocate([.1, -.2], [1., 2.], e, forecast)
    occupancy(0., float(core.life.xchem.l.d_serine), 1., 1., 1.)
    assert data_sha256(core.export_runtime_state()) == before
