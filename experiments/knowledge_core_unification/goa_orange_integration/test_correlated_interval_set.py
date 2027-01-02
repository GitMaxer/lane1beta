import numpy as np
from .candidate_set_calibration import RankedObservation,fit_candidate_set,apply_candidate_set
from .interval_candidate_set import lift_candidate_set
from .correlated_interval_set import correlated_gap_bounds,lift_correlated_candidate_set

def test_exact_two_candidate_shared_denominator_and_always_minimum():
    r=correlated_gap_bounds((0.,20.),(10.,21.),'normalized_gap')
    assert r[0][0]==0. and r[0][1]<1e-100 and r[1][0]>1.999999999
    g=correlated_gap_bounds((0.,20.),(10.,21.),'gap')
    assert g[0][1]<1e-100 and g[1][0]<10. and g[1][1]>21.
def test_random_correlated_bounds_cover_exact_score_policies_and_tighten():
    rng=np.random.default_rng(27821)
    for n in (2,4,8):
        c=tuple(f'a{i}'for i in range(n))
        rows=tuple(RankedObservation(str(i),c,tuple(rng.uniform(-2,3,n)),c[i%n])for i in range(12))
        for mode in ('gap','normalized_gap'):
            cal=fit_candidate_set(rows,mode=mode)
            for _ in range(12):
                mid=rng.uniform(-3,4,n);rad=rng.uniform(0,1,n);lo=tuple(mid-rad);hi=tuple(mid+rad)
                plain=lift_candidate_set(cal,candidates=c,lower=lo,upper=hi);new=lift_correlated_candidate_set(cal,candidates=c,lower=lo,upper=hi);ranges=correlated_gap_bounds(lo,hi,mode)
                assert set(new.possible)<=set(plain.possible)and set(plain.guaranteed_numeric_inclusion)<=set(new.guaranteed_numeric_inclusion)
                for k in range(16):
                    z=rng.uniform(lo,hi);gap=z-z.min()
                    if mode=='normalized_gap':gap=gap/max(float(np.mean(gap)),1e-12)
                    assert all(l<=v<=h for (l,h),v in zip(ranges,gap))
                    actual=apply_candidate_set(cal,candidates=c,distances=tuple(z)).candidates
                    assert set(new.guaranteed_numeric_inclusion)<=set(actual)<=set(new.possible)
def test_floor_ties_and_large_common_offset():
    for lo,hi in (((0.,0.,0.),(1e-14,2e-14,3e-14)),((1e12-1.,1e12-2.),(1e12,1e12-1.))):
        for mode in ('normalized_gap','gap'):
            r=correlated_gap_bounds(lo,hi,mode)
            for z in (np.array(lo),np.array(hi),np.array(lo)*.5+np.array(hi)*.5):
                gap=z-z.min()
                if mode=='normalized_gap':gap=gap/max(float(gap.mean()),1e-12)
                assert all(l<=v<=h for (l,h),v in zip(r,gap))
