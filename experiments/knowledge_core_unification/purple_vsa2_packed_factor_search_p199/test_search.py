import numpy as np
import pytest
from experiments.knowledge_core_unification.purple_vsa2_packed_factor_search_p199.search import Search

def test_exact_full_top_two_pos_neg_and_ties():
    rng=np.random.default_rng(42)
    for d in (64,128,256,512):
        s=Search(tuple(rng.choice([-1,1],(n,d)) for n in (3,4,2,3,2)))
        for _ in range(25):
            q=rng.integers(-2,3,d);assert s.full(q)==s.packed(q)
        for q in (np.zeros(d,dtype=int),np.ones(d,dtype=int),-np.ones(d,dtype=int),np.full(d,2),np.full(d,-2)):
            assert s.full(q)==s.packed(q)
        with pytest.raises(ValueError):s.packed(np.full(d,3))
        with pytest.raises(ValueError):s.packed(np.zeros(d+64,dtype=int))
