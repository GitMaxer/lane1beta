import numpy as np
from .partition_local_metric import PartitionLocalMetric
from .partition_score_bounds import bound_partition_scores
from .partition_joint_bounds import bound_partition_joint

def test_joint_actual_partial_target_and_query_score_pair_enclosures():
    rng=np.random.default_rng(27809);D=5;m=PartitionLocalMetric('a','b',D,tuple(np.r_[rng.uniform(-2,2,D),rng.uniform(0,3,D*D)]),.01,1,True)
    y=rng.normal(size=(8,D));x=rng.normal(size=D)
    for sx,sy in ((0.,0.),(.25,.5),(1.,0.),(0.,1.),(2.,2.)):
        lo=x-sx;hi=x+sx;yl=y-sy;yh=y+sy
        z=bound_partition_joint(m,lo,hi,yl,yh)
        if sy==0.:
            old=bound_partition_scores(m,lo,hi,y)
            assert z.pair_winner==old.pair_winner and np.allclose(z.pair_lower,old.pair_lower,atol=1e-8,rtol=1e-8)and np.allclose(z.pair_upper,old.pair_upper,atol=1e-8,rtol=1e-8)
        for _ in range(60):
            xx=rng.uniform(lo,hi);yy=rng.uniform(yl,yh);scores=m.score(xx[None],yy,source_view='a',target_view='b')[0];gap=scores[:,None]-scores[None,:]
            for a,b in ((z.independent_lower,z.independent_upper),(z.ratio_lower,z.ratio_upper)):
                assert np.all(scores>=a)and np.all(scores<=b)
            assert np.all(gap>=z.pair_lower)and np.all(gap<=z.pair_upper)
            actual=int(np.argmin(scores));assert actual in z.pair_possible
            if z.pair_winner is not None:assert z.pair_winner==actual
        assert not z.execution_permitted

def test_all_negative_target_box_and_cross_zero_square():
    D=3;m=PartitionLocalMetric('a','b',D,(-2.,1.,-1.,*([1.]*(D*D))),.01,1,True)
    a=np.array([[-3.,-4.,-1.],[-1.,-2.,-3.]])
    b=np.array([[-1.,-2.,1.],[1.,2.,-1.]])
    lo=np.array([-2.,-1.,0.]);hi=np.array([-1.,2.,3.]);z=bound_partition_joint(m,lo,hi,a,b)
    for x in (lo,hi):
        for y in (a,b,(a+b)*.5):
            s=m.score(x[None],y,source_view='a',target_view='b')[0]
            assert np.all(s>=z.ratio_lower)and np.all(s<=z.ratio_upper)
