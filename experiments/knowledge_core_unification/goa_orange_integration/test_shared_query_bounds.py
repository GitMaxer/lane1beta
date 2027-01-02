import numpy as np
from .shared_query_bounds import difference_upper,refine_possible
from .observed_facet_bounds import facet_bounds,rank_observed_facets
from .test_observed_facet_bounds import setup

def test_bounds_cover_random_completions_and_exact_vertices():
    rng=np.random.default_rng(21611)
    q=rng.dirichlet([1,1,1],size=7);x=rng.dirichlet([1,1,1],size=(14,7))
    qm=rng.random(7)<.5;xm=rng.random((14,7))<.4
    Q=q.copy();X=x.copy();Q[qm]=np.nan;X[xm]=np.nan;w=rng.uniform(.1,2,7)
    U=difference_upper(Q,X,weights=w)
    for _ in range(256):
        q[qm]=rng.dirichlet([1,1,1],size=qm.sum());x[xm]=rng.dirichlet([1,1,1],size=xm.sum())
        d=np.sum((q-x)**2,axis=-1)@w
        assert np.all(d[:,None]-d[None,:]<=U+1e-12)
    assert np.diag(U).tolist()==[0.]*14
    # Independent maximization at vertices for known a,b; if a unknown,
    # its point may match query, needed to attain a negative minimum.
    x=np.array([[[.1,.2,.7]],[[.3,.3,.4]],[[np.nan]*3]])
    U=difference_upper([[np.nan]*3],x)
    v=1+np.sum(x[:2,0]**2,axis=-1)[:,None]-2*x[:2,0]
    assert abs(U[0,1]-max(v[0]-v[1]))<1e-7
    assert abs(U[2,0]-(2-v[0].min()))<1e-7
    assert abs(U[0,2]-v[0].max())<1e-7

def test_shared_query_cancellation_gains_and_cap():
    # Two candidates agree on missing query facet, but one is strictly
    # nearer on known facet. Loose independent intervals cannot separate.
    q=np.array([[np.nan]*3,[1.,0,0]])
    x=np.array([[[.2,.3,.5],[1.,0,0]],[[.2,.3,.5],[.5,.5,0]]])
    lo,hi,_=facet_bounds(q,x);possible=tuple(map(int,np.flatnonzero(lo<=hi.min())))
    assert possible==(0,1)
    r=refine_possible(q,x,possible)
    assert r.possible==(0,) and r.eliminations[0][:2]==(1,0) and r.eliminations[0][2]<0
    bigger=np.repeat(x,2,axis=0)
    assert refine_possible(q,bigger,(0,1,2,3),max_candidates=2).status=='scope_exceeds_cap'

def test_live_opt_in_preserves_receipts_and_read_count():
    b,s,r,_=setup();a=rank_observed_facets(b,namespace='g49-facets',spec=s,queries=(r[3],),candidates=r[:3])
    z=rank_observed_facets(b,namespace='g49-facets',spec=s,queries=(r[3],),candidates=r[:3],refine_shared_query=True)
    assert a.hkb_calls==z.hkb_calls and a.results[0].rows==z.results[0].rows
    assert set(z.results[0].possible)<=set(a.results[0].possible)
    assert not z.results[0].execution_permitted
