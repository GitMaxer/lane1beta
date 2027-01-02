import struct
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .benchmark_directed_score_bounds import model
from .directed_score_bounds import PreparedDirectedScore
from .progressive_directed_cells import progressive_directed_read

def test_actual_numeric_winner_nonanticipating_nested_and_missing():
    rng=np.random.default_rng(27501);d=4;m=model('cross_full',2*d,rng);mean=rng.normal(size=2*d);scale=np.exp(rng.uniform(-1,1,d*2));x=rng.normal(size=2*d)
    p=rng.dirichlet([.25,.25,.25],size=(6,d));prepared=PreparedDirectedScore(m,x,mean,scale)
    score=m.score(x[None],((p@_SIMPLEX).reshape(len(p),2*d)-mean)/scale,source_view='a',target_view='b')[0]
    for policy in ('adaptive','fixed_uniform','fixed_query'):
        r=progressive_directed_read(prepared,p,budget_bits=6*d*2*12,policy=policy,max_depth=12)
        assert np.all(np.array(r.lower)<=score) and np.all(score<=np.array(r.upper))
        assert r.winner is None or r.winner==int(np.argmin(score))
        assert len(r.refinement_records)==r.logical_bits//2*5
        depths=np.zeros_like(p[:,:,0],dtype=int);codes=depths.copy()
        for i,j,k,child in struct.iter_unpack('!HBBB',r.refinement_records):
            assert k==depths[i,j]+1 and 0<=child<4
            depths[i,j]=k;codes[i,j]=codes[i,j]*4+child
        assert np.array_equal(depths,r.depths) and np.array_equal(codes,r.codes)
    missing=p.copy();missing[0,0]=np.nan
    a=progressive_directed_read(prepared,missing,budget_bits=200,policy='adaptive')
    assert a.depths[0][0]==0 and all(not(i==0 and j==0)for i,j,k,c in struct.iter_unpack('!HBBB',a.refinement_records))

def test_same_revealed_prefix_produces_same_choices():
    rng=np.random.default_rng(27503);d=2;m=model('cross_diagonal',2*d,rng);p=rng.dirichlet([1,1,1],size=(4,d))
    prepared=PreparedDirectedScore(m,np.ones(2*d),np.zeros(2*d),np.ones(2*d))
    q=p.copy();q[3,1]=rng.dirichlet([1,1,1])
    a=progressive_directed_read(prepared,p,budget_bits=2,policy='adaptive',stop_when_certified=False)
    b=progressive_directed_read(prepared,q,budget_bits=2,policy='adaptive',stop_when_certified=False)
    # First requested candidate/facet is based only on full cell bounds,
    # even if its concealed value (child) differs.
    assert a.refinement_records[:4]==b.refinement_records[:4]
