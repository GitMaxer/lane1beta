import numpy as np
from tools.probes.deep_research.native_guarded_role_polarity import fit_guarded_polarity,locate_guarded_polarity
from tools.probes.deep_research.native_contextual_role import _fingerprints
from tools.probes.deep_research.native_role_context_guard import ContextGuard

def test_second_live_requires_observed_negative_prefix():
    T=np.eye(64,dtype=np.float32);pq=[(4,5),(6,5),(4,7),(6,7)]
    a=lambda x,y:T[[0,1,x,8,2,y,3]]
    f=lambda x,y:T[[0,1,x,9,10,2,y,3]]
    s=lambda x,y:T[[0,10,1,x,9,2,y,3]]
    model=fit_guarded_polarity([[a(x,y) for x,y in pq]],[[f(x,y) for x,y in pq]],[[s(x,y) for x,y in pq]])
    guard=ContextGuard((_fingerprints(T[[0]])[0],),4,4)
    assert locate_guarded_polarity(f(12,13),model,guard)[0]==2
    assert locate_guarded_polarity(s(12,13),model,guard)[0]==6
    assert locate_guarded_polarity(T[[0,1,12,9,2,13,3]],model,guard)[1]["status"]=="unresolved"
    assert locate_guarded_polarity(T[[0,10,1,12,9,10,2,13,3]],model,guard)[1]["status"]=="conflicting"
