"""Fit-only source-disjoint conservative spike budget."""
import numpy as np
from ..y394.budget_profile import profile
def conservative(schedules):
    x=np.asarray(schedules);p=profile(x);m=p['median'].astype(int).reshape(-1);lo=p['minimum'].reshape(-1);hi=p['maximum'].reshape(-1);target=int(x.sum(axis=(1,2)).min());v=m.copy()
    # Minimize integer squared shift from fit-only median within observed
    # per-coordinate envelope and minimum observed total count.
    while int(v.sum())!=target:
        positive=int(v.sum())<target;ids=np.flatnonzero(v<hi) if positive else np.flatnonzero(v>lo)
        if not len(ids):raise AssertionError('profile budget infeasible')
        costs=2*(v[ids]-m[ids])+1 if positive else -2*(v[ids]-m[ids])+1
        i=ids[np.lexsort((ids,costs))[0]];v[i]+=1 if positive else -1
    assert np.all(v>=lo) and np.all(v<=hi) and int(v.sum())==target
    return v.reshape(8,2)
