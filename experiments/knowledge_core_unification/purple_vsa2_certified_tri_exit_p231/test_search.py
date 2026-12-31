import numpy as np
from experiments.knowledge_core_unification.purple_vsa2_certified_tri_exit_p231.search import Search
from experiments.knowledge_core_unification.purple_vsa2_shared_tri_search_p226.search import Shared
from experiments.knowledge_core_unification.purple_vsa2_resonator_p192.resonator import product

def test_exact_early_certificate():
    rng=np.random.default_rng(42)
    for w in (256,512):
        books=tuple(rng.choice([-1,1],(n,w)) for n in (7,5,4,3,2));s=Search(books);ref=Shared(books);q0=product(books,(0,0,0,0,0));q1=product(books,(1,1,1,1,1));certs=0
        for q in [rng.integers(-2,3,w) for _ in range(24)]+[q0,q1,q0+q1,np.zeros(w,dtype=int)]:
            a,b=ref.qualified(q);want=None if a is not None and b is not None and a!=b else a if a is not None else b;got,cert=s.solve_certified(q);assert got==want;certs+=cert
        assert certs>=2
