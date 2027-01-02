import numpy as np
from .partition_local_metric import PartitionLocalMetric
from .candidate_set_calibration import RankedObservation,fit_candidate_set,apply_candidate_set
from .partition_rank_set import lift_shared_partition_rank_set

def test_random_actual_set_enclosure_and_finite_pair_qualification():
    r=np.random.default_rng(27809);D=4;n=8;m=PartitionLocalMetric('a','b',D,tuple(np.r_[r.uniform(-1,1,D),r.uniform(0,2,D*D)]),.01,1,True)
    y=r.normal(size=(n,D));x=r.normal(size=D);names=tuple(map(str,range(n)))
    for k in (1,3,7):
        cal=fit_candidate_set(tuple(RankedObservation(str(i),names,tuple(map(float,range(n))),str(k-1))for i in range(9)))
        for sx,sy in ((0.,0.),(.25,.25),(.5,0.),(0.,.5),(1.,1.)):
            lo=x-sx;hi=x+sx;yl=y-sy;yh=y+sy
            z=lift_shared_partition_rank_set(m,cal,candidates=names,query_lower=lo,query_upper=hi,target_lower=yl,target_upper=yh)
            assert set(z.possible)<=set(z.independent_possible)and set(z.independent_guaranteed)<=set(z.guaranteed)
            for _ in range(30):
                xx=r.uniform(lo,hi);yy=r.uniform(yl,yh);score=tuple(m.score(xx[None],yy,source_view='a',target_view='b')[0]);actual=apply_candidate_set(cal,candidates=names,distances=score).candidates
                assert set(z.guaranteed)<=set(actual)<=set(z.possible)and not z.execution_permitted

def test_exact_ties_and_insufficient_groups():
    D=3;m=PartitionLocalMetric('a','b',D,tuple([1.]*(D+D*D)),.01,1,True);x=np.zeros(D);y=np.array([[0.,0.,0.],[0.,0.,0.],[1.,1.,1.]]);c=('a','b','c')
    cal=fit_candidate_set(tuple(RankedObservation(str(i),c,(0.,1.,2.),'a')for i in range(9)))
    z=lift_shared_partition_rank_set(m,cal,candidates=c,query_lower=x,query_upper=x,target_lower=y,target_upper=y)
    assert set(('a','b'))<=set(z.possible) and set(z.guaranteed)<=set(('a','b'))
    cal=fit_candidate_set(tuple(RankedObservation(str(i),c,(0.,1.,2.),'a')for i in range(4)))
    z=lift_shared_partition_rank_set(m,cal,candidates=c,query_lower=x,query_upper=x,target_lower=y,target_upper=y)
    assert z.status=='insufficient_groups_full_set'and z.possible==c and z.guaranteed==c
