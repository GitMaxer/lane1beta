import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .benchmark_directed_score_bounds import model
from .directed_score_bounds import PreparedDirectedScore
from .candidate_set_calibration import RankedObservation,fit_candidate_set,apply_candidate_set
from .progressive_interval_set import progressive_calibrated_read
from .round_progressive_directed import replay_rounds

def test_exact_set_progressive_bounds_and_replay():
    rng=np.random.default_rng(27811);n=6;d=3;m=model('cross_full',2*d,rng);mean=rng.normal(size=2*d);scale=np.exp(rng.uniform(-1,1,d*2));x=rng.normal(size=2*d)
    p=rng.dirichlet([.25,.25,.25],size=(n,d));prepared=PreparedDirectedScore(m,x,mean,scale)
    score=m.score(x[None],((p@_SIMPLEX).reshape(len(p),2*d)-mean)/scale,source_view='a',target_view='b')[0]
    c=tuple(f'a{i}'for i in range(n))
    # Independently supplied calibration numeric scores and observed labels,
    # no held score used for fitting the set threshold.
    obs=tuple(RankedObservation(str(i),c,tuple(rng.uniform(-2,3,n)),c[i%n])for i in range(10))
    for mode in ('rank','gap','normalized_gap'):
        cal=fit_candidate_set(obs,mode=mode);exact=apply_candidate_set(cal,candidates=c,distances=tuple(score)).candidates
        for policy in ('adaptive','fixed_uniform','fixed_query'):
            r=progressive_calibrated_read(prepared,cal,candidates=c,points=p,budget_bits=2*n*d*12,policy=policy,max_depth=12)
            assert set(r.guaranteed_numeric_inclusion)<=set(exact)<=set(r.possible)
            assert not r.exact_numeric_set or r.possible==exact
            dd,cc,rr=replay_rounds(r.round_wire,n,d,max_depth=12)
            assert np.array_equal(dd,r.depths)and np.array_equal(cc,r.codes)and rr==r.rounds
def test_insufficient_groups_zero_bits_and_missing_control():
    rng=np.random.default_rng(27813);p=rng.dirichlet([1,1,1],size=(4,2));p[0,0]=np.nan
    prepared=PreparedDirectedScore(model('raw_diagonal',4,rng),np.zeros(4),np.zeros(4),np.ones(4));c=('a','b','c','d')
    rows=tuple(RankedObservation(str(i),c,(0.,1.,2.,3.),'a')for i in range(4))
    cal=fit_candidate_set(rows)
    r=progressive_calibrated_read(prepared,cal,candidates=c,points=p,budget_bits=64)
    assert r.logical_bits==0 and r.exact_numeric_set and r.possible==c and r.round_wire==b''
    cal=fit_candidate_set(tuple(RankedObservation(str(i),c,(0.,1.,2.,3.),'a')for i in range(9)))
    r=progressive_calibrated_read(prepared,cal,candidates=c,points=p,budget_bits=64)
    assert r.depths[0][0]==0 and not r.factual_match_verified
