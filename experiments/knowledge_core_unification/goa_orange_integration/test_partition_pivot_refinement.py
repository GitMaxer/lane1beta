import struct
import numpy as np
from .partition_local_metric import PartitionLocalMetric
from .partition_joint_refinement import refine_partition_joint,replay_joint_prefix

def test_pivot_uses_source_prefix_only_and_keeps_all_candidates_in_proof():
    r=np.random.default_rng(27809);D=4;n=8;m=PartitionLocalMetric('a','b',D,tuple(np.r_[r.uniform(-1,1,D),r.uniform(0,2,D*D)]),.01,1,True)
    lo=np.full(D,-2.);hi=np.full(D,2.);yl=np.full((n,D),-2.);yh=np.full((n,D),2.)
    for pol in ('pivot_linear','pivot_context'):
        a=r.uniform(lo,hi);b=r.uniform(lo,hi);y=r.uniform(yl,yh);z=r.uniform(yl,yh)
        results=[(refine_partition_joint(m,lo,hi,yl,yh,x,t,budget_bits=64,round_width=4,policy=pol),x,t)for x,t in ((a,y),(b,z))]
        A,B=results[0][0],results[1][0]
        assert tuple(t[0]>>1 for t in struct.iter_unpack('!H',A.records[:8]))==tuple(t[0]>>1 for t in struct.iter_unpack('!H',B.records[:8]))
        for v,x,t in results:
            assert len(v.records)==2*v.logical_bits and replay_joint_prefix(lo,hi,yl,yh,v.records)==(v.query_lower,v.query_upper,v.target_lower,v.target_upper)
            actual=int(np.argmin(m.score(x[None],t,source_view='a',target_view='b')[0]));assert actual in v.possible
            if v.winner is not None:assert v.winner==actual

def test_robust_winner_stops_without_reading():
    D=3;m=PartitionLocalMetric('a','b',D,tuple([1.]*(D+D*D)),.01,1,True);x=np.zeros(D);y=np.array([[0.,0.,0.],[8.,8.,8.]])
    for pol in ('pivot_linear','pivot_context'):
        lo=x-.01;hi=x+.01;yl=y-.01;yh=y+.01
        z=refine_partition_joint(m,lo,hi,yl,yh,x,y,budget_bits=32,policy=pol)
        assert z.winner==0 and z.logical_bits==0
