import numpy as np
from experiments.knowledge_core_unification.purple_vsa2_specialized_tri_kernel_p229.search import Shared
from experiments.knowledge_core_unification.purple_vsa2_streamed_factor_search_p200.search import Search

def test_dual_exact_scores():
    rng=np.random.default_rng(42)
    for w in (256,512):
        a=tuple(rng.choice([-1,1],(n,w)) for n in (7,5,4,3,2));g=w//2;h=w//4;s=Shared(a);r=Search(tuple(x[:,:g+h] for x in a));e=Search(tuple(np.concatenate((x[:,:g],x[:,-h:]),axis=1) for x in a))
        for q in [rng.integers(-2,3,w) for _ in range(24)]+[np.zeros(w,dtype=int),np.ones(w,dtype=int),-np.ones(w,dtype=int),np.full(w,2)]:assert s.raw(q)==(r.solve(q[:g+h]),e.solve(np.concatenate((q[:g],q[-h:]))))
