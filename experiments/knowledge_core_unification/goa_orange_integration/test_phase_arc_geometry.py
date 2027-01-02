import numpy as np
import pytest
from .phase_arc_geometry import phase_cell,exact_phase,bind_arcs,resonance_bounds,strict_rank,cartesian_box_bounds,circle_box_bounds,TAU,_circle_box_arcs

def test_random_exact_held_bounds_wrapping_and_composition():
    rng=np.random.default_rng(25301)
    for d in (1,32,128,256):
        for k in (0,2,4,8,16):
            p=rng.uniform(-100000,100000,d);q=rng.uniform(-100000,100000,d);r=rng.uniform(-100000,100000,d)
            a=phase_cell(p,np.full(d,k));b=phase_cell(r,np.full(d,k))
            for inverse in (False,True):
                c=bind_arcs(a,b,inverse=inverse);bound=resonance_bounds(exact_phase(q),c)
                truth=float(np.mean(np.cos(TAU*(np.remainder(p,1.)+(-1 if inverse else 1)*np.remainder(r,1.)-np.remainder(q,1.)))))
                assert bound.lower-1e-12<=truth<=bound.upper+1e-12
            out=resonance_bounds(exact_phase(q),a)
            truth=float(np.mean(np.cos(TAU*(np.remainder(p,1.)-np.remainder(q,1.)))))
            assert out.lower<=truth<=out.upper
            if k in (2,4,8):
                for f in (cartesian_box_bounds,circle_box_bounds):
                    z=f(q,p,k//2);assert z.lower<=truth<=z.upper

def test_boundaries_and_exact_rank():
    p=np.r_[np.linspace(0,1,65),np.nextafter(.25,0),np.nextafter(.25,1)]
    for bit in (1,2,4,8):
        for q in (0.,.25,.5,.75,1.):
            a=circle_box_bounds(np.full(len(p),q),p,bit);truth=np.mean(np.cos(TAU*(p-q)))
            assert a.lower<=truth<=a.upper
    p=np.zeros(32);q=np.ones(32)*.5
    a=resonance_bounds(exact_phase(p),phase_cell(p,np.full(32,8)))
    b=resonance_bounds(exact_phase(p),phase_cell(q,np.full(32,8)))
    assert strict_rank(a,b)==1 and not a.execution_permitted

def test_missing_full_circle_and_caps():
    a=phase_cell([np.nan,0.],[0,2]);assert a.radius[0]==.5
    with pytest.raises(ValueError):phase_cell([np.nan],[1])
    with pytest.raises(ValueError):phase_cell(np.zeros(257),np.ones(257,dtype=int))
    with pytest.raises(ValueError):phase_cell([0.],[17])

def test_ordered_canonical_strict_rank_refuses_invalid_intervals():
    from .phase_arc_geometry import ResonanceInterval
    for a,b in ((1.,-1.),(float('nan'),0.),(-2.,0.),(0.,2.)):
        with pytest.raises(ValueError):ResonanceInterval(a,b)

def test_distinct_phase_cells_do_not_compare_by_bit_count():
    assert phase_cell([0.],[8])!=phase_cell([.5],[8])
