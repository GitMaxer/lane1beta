import numpy as np
from .role_priority import fit_models,clairvoyant_calls
from .benchmark_role_refinement_external import refine

def test_advisory_invariant_and_oracle_lower():
    rng=np.random.default_rng(21659)
    q=rng.dirichlet([1,1,1],size=(120,3,3));x=rng.dirichlet([1,1,1],size=(120,3,3));g=np.repeat(np.arange(5),24)
    models,_=fit_models(q,x,g,0)
    assert models['1.0'].numeric_nbytes==424
    for i in range(10):
        query=q[i];cand=x[i*12:(i+1)*12];qq=np.broadcast_to(query,cand.shape)
        score=models['1.0'].scores(qq,cand[:,0])
        modified=cand.copy();modified[:,1:]=rng.dirichlet([1,1,1],size=(12,2,3))
        np.testing.assert_array_equal(score,models['1.0'].scores(qq,modified[:,0]))
        oracle=int(np.argmin(np.sum((query-cand)**2,axis=(1,2,3))))
        for priority in (None,score,100-score):
            c,b,_=refine(query,cand,0,39,'best_first',priority)
            assert b==oracle and clairvoyant_calls(query,cand,0)<=c
