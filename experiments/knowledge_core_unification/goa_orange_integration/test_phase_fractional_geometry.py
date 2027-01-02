import numpy as np
import pytest
from .phase_fractional_geometry import fractional_wrapped_branches,branch_resonance,lifted_phase_cell,uniform_lifted_cell,fractional_lifted_arc
from .phase_arc_geometry import phase_cell,exact_phase,resonance_bounds,TAU

def test_fractional_winding_ambiguity_and_integer():
    a=phase_cell([.25],[8]);b=fractional_wrapped_branches(a,1,2)
    assert b.branches==2
    for theta in (.25,1.25):
        q=exact_phase([theta/2]);z=branch_resonance(q,b);assert z.upper==1. and z.lower<-.99
    c=fractional_wrapped_branches(a,2,1);assert c.branches==1
    assert branch_resonance(exact_phase([.5]),c).lower>.99
    z=fractional_lifted_arc(lifted_phase_cell([1.25],8,4),1,2)
    assert resonance_bounds(exact_phase([.625]),z).lower>.99
    assert resonance_bounds(exact_phase([.125]),z).upper<-.99

def test_random_exact_unwrapped_and_equal_uniform_control():
    rng=np.random.default_rng(25601)
    for d in (1,32,128,256):
        p=rng.uniform(-7.99,7.99,d);q=rng.uniform(-7.99,7.99,d)
        for k in (4,8):
            a=lifted_phase_cell(p,k,4);b=uniform_lifted_cell(p,k,4)
            assert np.array_equal(a.lo,b.lo)and np.array_equal(a.hi,b.hi)
            wrapped=phase_cell(p,np.full(d,k+4))
            for num,den in ((1,2),(3,2),(-1,3),(2,1),(0,1)):
                truth=np.mean(np.cos(TAU*(p-q)*num/den));query=exact_phase(q*num/den)
                x=resonance_bounds(query,fractional_lifted_arc(a,num,den));y=branch_resonance(query,fractional_wrapped_branches(wrapped,num,den))
                assert x.lower<=truth<=x.upper and y.lower<=truth<=y.upper

def test_boundaries_and_refusal():
    p=np.array([-8.,-1.,-.25,0.,.5,7.999999999])
    a=lifted_phase_cell(p,8,4);assert (a.lo<=p).all()and(a.hi>=p).all()
    with pytest.raises(ValueError):lifted_phase_cell([8.],8,4)
    with pytest.raises(ValueError):lifted_phase_cell([np.nan],8,4)
    with pytest.raises(ValueError):fractional_wrapped_branches(phase_cell([0.],[8]),1,17)

def test_near_dyadic_boundary_uniform_cell_equivalence():
    p=np.array([np.nextafter(v,s)for v in (-7.5,-1.,-.25,0.,.25,1.,7.5)for s in (-np.inf,np.inf)])
    for k in (4,8):
        a=lifted_phase_cell(p,k,4);b=uniform_lifted_cell(p,k,4)
        assert np.array_equal(a.lo,b.lo)and np.array_equal(a.hi,b.hi)

def test_branch_constructor_refuses_noncanonical_unbounded_phase_and_freezes():
    from .phase_fractional_geometry import PhaseBranches
    with pytest.raises(ValueError):PhaseBranches(np.array([[1e16]]),np.zeros((1,1)),0,1)
    with pytest.raises(ValueError):PhaseBranches(np.array([[1.]]),np.zeros((1,1)),0,1)
    with pytest.raises(ValueError):PhaseBranches(np.array([[.2]]),np.zeros((1,1)),0,True)
    p=np.array([[.2]]);r=np.zeros((1,1));b=PhaseBranches(p,r,0,1);p[0,0]=.8
    assert b.centers[0,0]==.2 and not b.centers.flags.writeable and not b.radii.flags.writeable
