import numpy as np
from experiments.knowledge_core_unification.purple_vsa2_tri_erase_dispatch_p256.search import Dispatch
from experiments.knowledge_core_unification.purple_vsa2_specialized_tri_kernel_p229.search import Shared
from experiments.knowledge_core_unification.purple_vsa2_resonator_p192.resonator import product
def test_dispatch_both_exact_routes():
    rng=np.random.default_rng(11851)
    for w in (256,512):
        books=tuple(rng.choice([-1,1],(n,w)) for n in (7,5,4,3,2));s=Dispatch(books);ref=Shared(books);q0=product(books,(0,0,0,0,0));q1=product(books,(1,1,1,1,1));routes=[]
        for q in [rng.integers(-2,3,w) for _ in range(64)]+[q0,q1,q0+q1,np.zeros(w,dtype=int)]:
            a,b=ref.qualified(q);want=None if a is not None and b is not None and a!=b else a if a is not None else b;got,route=s.solve_certified(q);assert got==want;routes.append(route)
        assert routes[-1]=="geometry_refusal" and routes[-2]=='direct_weighted' and 'positive_certificate' in routes
        assert s.bytes==ref.bytes
