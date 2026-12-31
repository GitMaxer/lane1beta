import numpy as np
import pytest
from experiments.knowledge_core_unification.purple_vsa2_streamed_factor_search_p200.search import Search
from experiments.knowledge_core_unification.purple_vsa2_packed_factor_search_p199.search import Search as Ref

def test_exact_and_compact():
    rng=np.random.default_rng(42)
    for d in (64,128,256,512):
        books=tuple(rng.choice([-1,1],(n,d)) for n in (33,17,2,3,2));s=Search(books);r=Ref(books)
        assert s.bytes<r.pA.nbytes+r.pB.nbytes
        for q in [rng.integers(-2,3,d) for _ in range(25)]+[np.full(d,k) for k in (-2,-1,0,1,2)]:assert r.full(q)==s.solve(q)
        with pytest.raises(ValueError):s.solve(np.full(d,3))
        with pytest.raises(ValueError):s.solve(np.zeros(d+64,dtype=int))
        with pytest.raises(ValueError):Search(books[:4])
