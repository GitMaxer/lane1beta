import numpy as np
import pytest
from .candidate_set_calibration import RankedObservation,fit_candidate_set,apply_candidate_set
from .interval_candidate_set import lift_candidate_set

def test_exact_ties_match_direct_and_partial_contains_all_samples():
    rng=np.random.default_rng(27801);c=tuple(f'a{i}'for i in range(8))
    rows=tuple(RankedObservation(str(i),c,tuple(rng.uniform(-2,3,len(c))),c[i%len(c)])for i in range(12))
    for mode in ('rank','gap','normalized_gap'):
        p=fit_candidate_set(rows,mode=mode)
        for rep in range(40):
            mid=rng.uniform(-3,4,len(c));radius=rng.uniform(0,.5,len(c));lo=tuple(mid-radius);hi=tuple(mid+radius)
            lift=lift_candidate_set(p,candidates=c,lower=lo,upper=hi)
            for _ in range(12):
                z=tuple(rng.uniform(lo,hi));actual=apply_candidate_set(p,candidates=c,distances=z).candidates
                assert set(lift.guaranteed_numeric_inclusion)<=set(actual)<=set(lift.possible)
            point=tuple(np.round(mid,1));exact=lift_candidate_set(p,candidates=c,lower=point,upper=point)
            assert exact.exact_numeric_set and exact.possible==apply_candidate_set(p,candidates=c,distances=point).candidates
def test_unresolved_and_full_policy_distinct():
    c=('a','b','c');rows=tuple(RankedObservation(str(i),c,(0.,1.,2.),'a')for i in range(9))
    p=fit_candidate_set(rows);r=lift_candidate_set(p,candidates=c,lower=(0.,None,2.),upper=(.1,None,2.1))
    assert r.possible==c and r.guaranteed_numeric_inclusion==() and not r.exact_numeric_set
    absent=fit_candidate_set(rows[:4]);r=lift_candidate_set(absent,candidates=c,lower=(0.,None,2.),upper=(.1,None,2.1))
    assert r.status=='unresolved_candidate_inventory'and r.possible==c and not r.exact_numeric_set and not r.factual_match_verified
    r=lift_candidate_set(absent,candidates=c,lower=(0.,1.,2.),upper=(.1,1.1,2.1));assert r.status=='insufficient_groups_full_set'and r.exact_numeric_set
    with pytest.raises(ValueError):lift_candidate_set(p,candidates=c,lower=(0.,1.,2.),upper=(.1,None,2.1))
