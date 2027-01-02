import numpy as np
from .correlated_interval_set import correlated_gap_bounds
from .fast_correlated_interval_set import fast_normalized_gap_bounds

def test_outward_fast_contains_exact_reference_at_random_scales_and_ties():
    rng=np.random.default_rng(27851)
    for n in (1,2,4,8,16,32):
        for i in range(12):
            scale=10.**rng.uniform(-13,10);offset=1e12-1e4 if i%4==0 and scale<100 else 0.
            l=tuple(offset+scale*rng.uniform(-2,3,n));h=tuple(np.array(l)+scale*rng.uniform(0,1,n))
            if i%3==0:h=h[:1]+l[1:]
            r=correlated_gap_bounds(l,h,'normalized_gap',engine='sweep');f=fast_normalized_gap_bounds(l,h)
            # n1 exact numeric zero; reference deliberately tiny outward pad.
            if n>1:assert all(a<=c and d<=b for (a,b),(c,d)in zip(f,r))
            for _ in range(4):
                z=rng.uniform(l,h);gap=z-z.min();gap=gap/max(float(gap.mean()),1e-12)
                assert all(a<=v<=b for (a,b),v in zip(f,gap))
def test_exact_order_two_candidates_tight_normalized_gap():
    r=fast_normalized_gap_bounds((0.,20.),(10.,21.))
    assert r[0][1]<1e-6 and r[1][0]>1.999999

def test_progressive_fast_correlated_exact_numeric_set_safety():
    from .benchmark_directed_score_bounds import model
    from .directed_score_bounds import PreparedDirectedScore
    from .progressive_interval_set import progressive_calibrated_read
    from .candidate_set_calibration import RankedObservation,fit_candidate_set,apply_candidate_set
    from ..goa_orange.cross_space import _SIMPLEX
    rng=np.random.default_rng(27853);n=6;d=3;m=model('cross_full',2*d,rng);mean=np.zeros(2*d);scale=np.ones(2*d);x=rng.normal(size=2*d)
    p=rng.dirichlet([.25,.25,.25],size=(n,d));prepared=PreparedDirectedScore(m,x,mean,scale)
    score=m.score(x[None],(p@_SIMPLEX).reshape(n,2*d),source_view='a',target_view='b')[0];names=tuple(f'a{i}'for i in range(n))
    obs=tuple(RankedObservation(str(i),names,tuple(rng.uniform(-2,3,n)),names[i%n])for i in range(10))
    cal=fit_candidate_set(obs,mode='normalized_gap');exact=apply_candidate_set(cal,candidates=names,distances=tuple(score)).candidates
    for engine in ('independent','correlated_exact','correlated_fast'):
        v=progressive_calibrated_read(prepared,cal,candidates=names,points=p,budget_bits=2*n*d*8,round_width=8,set_engine=engine)
        assert v.set_engine==engine and set(v.guaranteed_numeric_inclusion)<=set(exact)<=set(v.possible)
        if v.exact_numeric_set:assert v.possible==exact
