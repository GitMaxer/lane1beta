import numpy as np
from .rank_boundary_priority import rank_boundary_influence
from .interval_candidate_set import lift_candidate_set
from .candidate_set_calibration import RankedObservation,fit_candidate_set

def test_brute_strict_ties_and_exact_rank_set_diagnostic():
    lo=(0.,1.,1.,2.,3.);hi=(2.,1.,3.,5.,4.);k=2
    z=rank_boundary_influence(lo,hi,k)
    a=tuple(sum(hi[i]<lo[j]for i in range(len(lo))if i!=j)for j in range(len(lo)))
    b=tuple(sum(lo[i]<hi[j]for i in range(len(lo))if i!=j)for j in range(len(lo)))
    w=tuple(1/min(k-a[j],b[j]-k+1)if a[j]<k<=b[j]else 0. for j in range(len(lo)))
    expected=tuple(sum(w[j]for j in range(len(lo))if i!=j and lo[i]<hi[j]and not hi[i]<lo[j])+w[i]*sum(lo[j]<hi[i]and not hi[j]<lo[i]for j in range(len(lo))if j!=i)for i in range(len(lo)))
    assert z.certainly_less==a and z.possibly_less==b and z.weights==w and np.allclose(z.influence,expected)
    names=tuple(map(str,range(len(lo))));cal=fit_candidate_set(tuple(RankedObservation(str(i),names,(0.,1.,2.,3.,4.),'1')for i in range(9)))
    r=lift_candidate_set(cal,candidates=names,lower=lo,upper=hi)
    assert set(r.possible)-set(r.guaranteed_numeric_inclusion)=={names[j]for j,x in enumerate(z.ambiguous)if x}

def test_resolved_rank_no_influence():
    z=rank_boundary_influence((0.,2.,3.),(1.,2.,4.),1)
    assert z.influence==(0.,0.,0.)
