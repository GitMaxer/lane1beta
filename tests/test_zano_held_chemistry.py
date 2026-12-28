import math
import pytest

from tools.probes.zano_research.held_chemistry import (
    held_availability,disjoint_diffusion,strang_diagnostic,audit)


def test_held_availability_analytic_semigroup_and_extreme_rates():
    a=.73;o=.8;d=.4;r=.2;rate=r+d*o
    expected=r/rate+(a-r/rate)*math.exp(-rate*2.)
    assert held_availability(a,o,d,r,2.)==pytest.approx(expected,abs=2e-16)
    direct=held_availability(a,o,d,r,2.)
    split=held_availability(held_availability(a,o,d,r,.8),o,d,r,1.2)
    assert direct==pytest.approx(split,abs=2e-16)
    assert held_availability(a,o,d,r,0.)==a
    assert held_availability(a,o,0.,0.,1e308)==a
    assert held_availability(a,o,1e308,0.,1e308)==0.
    with pytest.raises(ValueError):held_availability(a,1.,1e308,1e308,1.)


def test_disjoint_exact_pair_orientation_and_mass():
    a=(1.,0.,.2,.7,.5)
    edges=((0,1,.4),(2,3,.7))
    q=disjoint_diffusion(a,edges,2.)
    alpha=-.5*math.expm1(-1.6)
    assert q[:2]==(1-alpha,alpha)
    assert q[4]==a[4]
    assert math.fsum(q)==pytest.approx(math.fsum(a),abs=1e-15)
    assert q==disjoint_diffusion(a,((3,2,.7),(1,0,.4)),2.)
    assert disjoint_diffusion(a,edges,0.)==a
    assert disjoint_diffusion(a,edges+((1,2,0.),),2.)==q


def test_overlap_reject_and_diagnostic_order_invariant():
    a=(1.,0.,0.)
    edges=((0,1,1.),(1,2,1.))
    with pytest.raises(ValueError):disjoint_diffusion(a,edges,1.)
    x=strang_diagnostic(a,edges,1.,substeps=4)
    assert x==strang_diagnostic(a,tuple((j,i,r) for i,j,r in reversed(edges)),1.,substeps=4)
    assert all(v>=0 for v in x)
    assert math.fsum(x)==pytest.approx(1.,abs=1e-14)
    with pytest.raises(ValueError):strang_diagnostic(a,edges,1.,substeps=65)


@pytest.mark.parametrize("a,e,t",[((1.,0.),((0,1,1.),(1,0,2.)),1.),
                                  ((1.,float("nan")),(),1.),
                                  ((1.,0.),((True,1,1.),),1.),
                                  ((10**1000,0.),(),1.),
                                  ((1.,0.),(),-1.)])
def test_invalid_graph(a,e,t):
    with pytest.raises(ValueError):disjoint_diffusion(a,e,t)


def test_actual_native_and_noncommuting_falsifications():
    result=audit()
    assert result["disjoint_trials"]==120
    assert result["disjoint_max_abs_error"]<4e-15
    assert result["disjoint_max_mass_roundoff"]<4e-15
    assert result["overlapping_forward"]!=result["overlapping_reverse"]
    assert result["overlapping_forward"]!=result["overlapping_exact"]
    assert result["strang_l2"][-1]<result["strang_l2"][0]/500
    a=result["availability_occupancy_order"]
    assert a["held_0_then_1"]<a["average_held"]<a["held_1_then_0"]
    n=result["native"]
    assert n["native_neighbor"]==0.<n["graph_neighbor"]
    assert n["native_source_mass_edge_center"][0]<n["native_source_mass_edge_center"][1]
    assert n["pure_binding_after_short_interval"]!=n["algebraic_concentration_one"]
