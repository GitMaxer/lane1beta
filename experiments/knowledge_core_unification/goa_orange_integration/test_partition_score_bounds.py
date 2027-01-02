import itertools
import numpy as np
from scipy.special import softmax
from .partition_score_bounds import ratio_bounds_fast,gatebox_bounds,DecimalRatioReference,bound_partition_scores
from .partition_local_metric import PartitionLocalMetric

def test_ratio_exact_vertex_reference_and_extreme_ranges():
    r=np.random.default_rng(27809)
    for n in (2,3,6):
        lo=r.normal(size=n)-3;hi=lo+r.uniform(0,5,n);v=r.normal(size=(8,n))
        a,b=ratio_bounds_fast(lo,hi,v);c,d=gatebox_bounds(lo,hi,v);reference=DecimalRatioReference(lo,hi)
        vertices=np.array([np.where(z,hi,lo)for z in itertools.product((0,1),repeat=n)])
        values=softmax(vertices,axis=1)@v.T
        for i,row in enumerate(v):
            l,h=reference.bounds(row)
            assert a[i]<=l<=values[:,i].min()+1e-14 and b[i]>=h>=values[:,i].max()-1e-14
            assert c[i]<=values[:,i].min() and d[i]>=values[:,i].max()
    lo=np.array([-1e6,-1000.,0.]);hi=np.array([-999999.,1000.,0.]);v=np.array([[-1e9,1e9,-7.],[5.,5.,5.]])
    a,b=ratio_bounds_fast(lo,hi,v);reference=DecimalRatioReference(lo,hi)
    for i,row in enumerate(v):
        l,h=reference.bounds(row);assert a[i]<=l<=h<=b[i]

def test_actual_query_and_pair_bounds_partial_sources():
    rng=np.random.default_rng(27811);D=6;w=rng.uniform(-2,2,D);P=rng.uniform(0.,3.,(D,D));model=PartitionLocalMetric('a','b',D,tuple(np.r_[w,P.ravel()]),.01,1,True)
    y=rng.normal(size=(8,D));x=rng.normal(size=D)
    for scale in (0.,.25,1.,2.):
        lo=x-scale;hi=x+scale;z=bound_partition_scores(model,lo,hi,y)
        xx=rng.uniform(lo,hi,size=(100,D));scores=model.score(xx,y,source_view='a',target_view='b');gap=scores[:,:,None]-scores[:,None,:]
        for l,h in ((z.gatebox_lower,z.gatebox_upper),(z.ratio_lower,z.ratio_upper)):
            assert np.all(scores>=np.asarray(l))and np.all(scores<=np.asarray(h))
        assert np.all(gap>=np.asarray(z.pair_lower))and np.all(gap<=np.asarray(z.pair_upper))
        if z.pair_winner is not None:assert np.all(scores.argmin(axis=1)==z.pair_winner)
        assert set(scores.argmin(axis=1))<=set(z.pair_possible) and not z.execution_permitted
