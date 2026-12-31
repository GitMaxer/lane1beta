import numpy as np
from experiments.knowledge_core_unification.purple_vsa2_bounded_tri_scan_p247.search import Shared
from experiments.knowledge_core_unification.purple_vsa2_specialized_tri_kernel_p229.search import Shared as Ref
from experiments.knowledge_core_unification.purple_vsa2_resonator_p192.resonator import product
def test_exact_bound():
    rng=np.random.default_rng(11809)
    for w in (256,512):
        books=tuple(rng.choice([-1,1],(n,w)) for n in (7,5,4,3,2));s=Shared(books);ref=Ref(books);q0=product(books,(0,0,0,0,0));q1=product(books,(1,1,1,1,1))
        reduced=False
        for q in [rng.integers(-2,3,w) for _ in range(64)]+[q0,q1,q0+q1,np.zeros(w,dtype=int)]:
            a,b=s.raw(q),ref.raw(q);assert a==b and s.qualified(q,a)==ref.qualified(q,b);reduced|=sum(s.last_evaluated)<2*s.pairs
        assert reduced
