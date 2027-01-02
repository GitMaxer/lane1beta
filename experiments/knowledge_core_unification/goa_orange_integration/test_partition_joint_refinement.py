import struct
import numpy as np
from .partition_local_metric import PartitionLocalMetric
from .partition_joint_refinement import refine_partition_joint,replay_joint_prefix

def test_joint_source_blind_and_exact_replay():
    rng=np.random.default_rng(27809);D=4;n=5;m=PartitionLocalMetric('a','b',D,tuple(np.r_[rng.uniform(-1,1,D),rng.uniform(0,2,D*D)]),.01,1,True)
    lo=np.full(D,-2.);hi=np.full(D,2.);yl=np.full((n,D),-2.);yh=np.full((n,D),2.)
    for pol in ('uniform','balanced','linear','sensitivity'):
        a=rng.uniform(lo,hi);b=rng.uniform(lo,hi);y=rng.uniform(yl,yh);z=rng.uniform(yl,yh)
        results=[(refine_partition_joint(m,lo,hi,yl,yh,x,t,budget_bits=32,round_width=4,policy=pol),x,t)for x,t in ((a,y),(b,z))]
        A,B=results[0][0],results[1][0]
        assert tuple(t[0]>>1 for t in struct.iter_unpack('!H',A.records[:8]))==tuple(t[0]>>1 for t in struct.iter_unpack('!H',B.records[:8]))
        for v,x,t in results:
            assert v.logical_bits<=32 and len(v.records)==2*v.logical_bits and v.query_bits+v.target_bits==v.logical_bits
            assert replay_joint_prefix(lo,hi,yl,yh,v.records)==(v.query_lower,v.query_upper,v.target_lower,v.target_upper)
            actual=int(np.argmin(m.score(x[None],t,source_view='a',target_view='b')[0]));assert actual in v.possible
            if v.winner is not None:assert v.winner==actual
            assert not v.execution_permitted

def test_unknown_target_and_query_source_stay_unread():
    D=3;m=PartitionLocalMetric('a','b',D,tuple([1.]*(D+D*D)),.01,1,True)
    x=np.array([0.,np.nan,.5]);y=np.array([[0.,0.,np.nan],[1.,1.,1.]])
    z=refine_partition_joint(m,[-1.]*D,[1.]*D,[[-1.]*D]*2,[[1.]*D]*2,x,y,budget_bits=24,policy='sensitivity')
    assert all(t[0]>>1 not in (1,D+2)for t in struct.iter_unpack('!H',z.records))
    assert z.query_lower[1]==-1. and z.query_upper[1]==1. and z.target_lower[0][2]==-1. and z.target_upper[0][2]==1.
