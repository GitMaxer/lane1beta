import numpy as np
from .complete_group_budget import select_complete_groups
from .candidate_set_calibration import RankedObservation,fit_candidate_set

def test_full_group_budget_exact_no_fake_independent_rows():
    g=np.repeat(np.arange(10),18);x=np.arange(360.).reshape(180,2)
    for method in ('smallest','farthest'):
        a=select_complete_groups(x,g,budget=120,method=method)
        assert a.label_rows==108 and len(a.actor_groups)==6 and a.source_rows_considered==180 and not a.execution_permitted
        for k in a.actor_groups:assert set(np.flatnonzero(g==k))<=set(a.row_indices)
        rows=tuple(RankedObservation(str(k),('yes','no'),(0.,1.),'yes')for k in a.actor_groups)
        assert fit_candidate_set(rows,risk=(1,10)).threshold is None

def test_smallest_maximizes_complete_group_count_and_deterministic_ties():
    g=np.repeat(np.arange(4),[4,5,2,2]);x=np.zeros((len(g),3))
    a=select_complete_groups(x,g,budget=7,method='smallest')
    assert a.actor_groups==(2,3) and a.label_rows==4
    b=select_complete_groups(x,g,budget=9,method='smallest')
    assert b.actor_groups==(2,3,0) and b.label_rows==8
