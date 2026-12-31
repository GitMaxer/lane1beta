import numpy as np
import pytest
from experiments.knowledge_core_unification.purple_vsa2_revocation_factor_p219.search import Search
from experiments.knowledge_core_unification.purple_vsa2_resonator_p192.resonator import product
import itertools

def test_exact_runner_and_tombstones():
    rng=np.random.default_rng(42);books=tuple(rng.choice([-1,1],(n,128)) for n in (6,6,2,2,2));a=Search(books);b=Search(prev=a,removed=(1,3));
    for q in [rng.integers(-2,3,128) for _ in range(20)]+[np.zeros(128,dtype=int),np.ones(128,dtype=int)]:
        prev=a.full(q);x,re=b.refresh(q,prev);assert x==b.full(q);pairs=list(itertools.product(b.live_a,b.live_b,range(2),range(2),range(2)));rank=sorted(((int(product(books,k)@q),k) for k in pairs),key=lambda p:(-p[0],p[1]));assert (x.top.hi,x.top.winner)==rank[0] and (x.top.lo,x.top.runner)==rank[1];assert re==any(k[0] not in b.live_a or k[1] not in b.live_b for k in (prev.top.winner,prev.top.runner));
        with pytest.raises(ValueError):b.result(prev)
