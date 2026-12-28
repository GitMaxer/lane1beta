import itertools
import pytest
import torch
from tools.probes.basal_row_gain_feasibility import coefficients, solve, global_gain


def t(x):return torch.tensor(x,dtype=torch.float64)


def test_known_optimum_fractional_and_zero_cost():
    b,c=t([5.,4.,3.,1.,0.]),t([2.,1.,0.,4.,0.])
    assert torch.equal(solve(b,c,2.),t([.5,1.,1.,0.,0.]))
    assert torch.equal(solve(b,c,0.),t([0.,0.,1.,0.,0.]))
    assert torch.equal(solve(b,c,100.),t([1.,1.,1.,1.,0.]))
    assert float(b@solve(b,c,2.))>float(b@global_gain(b,c,2.))


def test_zero_budget_complete_overlap_impossible():
    assert not bool(solve(t([1.,2.,3.]),t([.1,1.,10.]),0.).any())


def test_tie_stable_and_very_small_cost_not_free():
    assert torch.equal(solve(t([2.,2.,2.]),t([1.,1.,1.]),1.5),t([1.,.5,0.]))
    assert torch.equal(solve(t([1.,2.]),t([1e-310,2e-310]),0.),t([0.,0.]))


@pytest.mark.parametrize('seed',range(8))
def test_optimal_vs_exhaustive_vertices(seed):
    gen=torch.Generator().manual_seed(seed)
    b=torch.randint(0,8,(5,),generator=gen).double()
    c=torch.randint(0,8,(5,),generator=gen).double()
    budget=float(c.sum())*.37
    rows=[]
    for pivot in range(5):
        for vals in itertools.product((0.,1.), repeat=4):
            v=t([*vals[:pivot],0.,*vals[pivot:]])
            left=budget-float(c@v)
            if left < 0:continue
            v[pivot]=min(1.,left/float(c[pivot])) if c[pivot] else 1.
            rows.append(float(b@v))
    result=solve(b,c,budget)
    assert float(c@result)<=budget+1e-12
    assert float(b@result)==pytest.approx(max(rows),abs=1e-12)


def test_coefficient_definition():
    b,c=coefficients(t([1.,2.]),t([[1.,0.],[0.,3.]]),t([.5,1.]),t([1.,.25]),t([.5,.5]))
    assert torch.equal(b,t([.5,1.])) and torch.equal(c,t([.25,.75]))


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),-1.,True])
def test_bad_budget(bad):
    for f in (solve,global_gain):
        with pytest.raises(ValueError):f(t([1.]),t([1.]),bad)


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),-1.])
def test_invalid_coefficients(bad):
    with pytest.raises(ValueError):solve(t([bad]),t([1.]),0.)
    with pytest.raises(ValueError):coefficients(t([1.]),t([[bad]]),t([1.]),t([1.]),t([1.]))


def test_reject_gain_alpha_and_shape():
    for a,h,p in ((t([2.]),t([1.]),t([1.])),(t([1.]),t([2.]),t([1.])),(t([1.]),t([1.]),t([.1])),(t([1.,1.]),t([1.]),t([1.]))):
        with pytest.raises(ValueError):coefficients(t([1.]),t([[1.]]),a,h,p)


def test_fractional_relaxation_is_not_a_strict_represented_budget_certificate():
    # The nearest binary64 to 1/10 lies just above the exact rational.
    # A rounded result needs an independent realized-cost admission gate.
    from fractions import Fraction
    exact = Fraction(1, 10)
    nearest = Fraction(float(exact))
    assert nearest * 10 > 1
    assert float(t([10.]) @ t([float(exact)])) == 1.0
    gain = solve(t([1.]), t([10.]), 1.)
    represented = Fraction(float(gain[0]))
    assert 0 <= represented <= 1
    # Accept a future conservative rounding change; do not require overrun.
    assert abs(represented - exact) <= Fraction(1, 2**55)
