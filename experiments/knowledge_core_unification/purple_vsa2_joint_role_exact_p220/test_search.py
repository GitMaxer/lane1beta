import numpy as np
from experiments.knowledge_core_unification.purple_vsa2_joint_role_exact_p220.search import Exact

def test_exact_all_blocks_and_ties():
    rng=np.random.default_rng(42);rows=tuple(rng.normal(size=(n,64)) for n in (7,5,4,3,2));rows=tuple(a/np.linalg.norm(a,axis=1,keepdims=True) for a in rows)
    for w in (256,512):
        s=Exact(rows,w,42)
        for q in [rng.integers(-2,3,w) for _ in range(24)]+[np.zeros(w,dtype=int),np.ones(w,dtype=int),-np.ones(w,dtype=int)]:assert s.exact(q)==s.dense(q)
