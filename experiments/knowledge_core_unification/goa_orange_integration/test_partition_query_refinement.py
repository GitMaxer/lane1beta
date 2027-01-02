import numpy as np
import pytest
from .partition_local_metric import PartitionLocalMetric
from .partition_query_refinement import refine_partition_query,replay_query_refinement

def test_same_prefix_slots_blind_and_actual_winner_safe():
    r=np.random.default_rng(27809);D=4;q=np.r_[r.uniform(-1,1,D),r.uniform(0,2,D*D)]
    m=PartitionLocalMetric('a','b',D,tuple(q),.01,1,True);Y=r.normal(size=(8,D));lo=np.full(D,-2.);hi=np.full(D,2.)
    for policy in ('uniform','linear','sensitivity'):
        a=r.uniform(lo,hi);b=r.uniform(lo,hi)
        x=refine_partition_query(m,Y,lo,hi,a,budget_bits=16,policy=policy,round_width=2)
        y=refine_partition_query(m,Y,lo,hi,b,budget_bits=16,policy=policy,round_width=2)
        assert tuple(z>>1 for z in x.records[:2])==tuple(z>>1 for z in y.records[:2])
        for v,z in ((x,a),(y,b)):
            assert v.logical_bits<=16 and len(v.records)==v.logical_bits and replay_query_refinement(lo,hi,v.records)==(v.lower,v.upper)
            assert np.all(z>=v.lower)and np.all(z<=v.upper)and not v.execution_permitted
            actual=int(np.argmin(m.score(z[None],Y,source_view='a',target_view='b')[0]))
            assert actual in v.possible
            if v.winner is not None:assert v.winner==actual

def test_missing_source_not_refined_and_outside_prefix_refuses():
    D=3;m=PartitionLocalMetric('a','b',D,tuple([1.]*(D+D*D)),.01,1,True);y=np.array([[0.,0.,0.],[1.,1.,1.]])
    z=refine_partition_query(m,y,[-1.]*D,[1.]*D,[0.,np.nan,.5],budget_bits=8,policy='sensitivity')
    assert all(v>>1!=1 for v in z.records)and z.lower[1]==-1. and z.upper[1]==1.
    with pytest.raises(ValueError):refine_partition_query(m,y,[-1.]*D,[1.]*D,[0.,2.,.5],budget_bits=8)
    with pytest.raises(ValueError):replay_query_refinement([-1.]*D,[1.]*D,b'\xff')
