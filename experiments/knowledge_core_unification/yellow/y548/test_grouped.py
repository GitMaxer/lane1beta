import random
from fractions import Fraction as F
from types import SimpleNamespace
import numpy as np,pytest
from experiments.knowledge_core_unification.yellow.y548.grouped import select,make_grouped
from experiments.knowledge_core_unification.yellow.y485.online import make_plan,verify_plan,digest
from experiments.knowledge_core_unification.yellow.y546.facets import split_count

def g(k):return [(i,i,1.0/(i+1)) for i in range(k)]
def test_whole_noninferior():
 a,b=select([g(7),g(7)],[list(range(8)),list(range(4))])
 assert (a.old_splits,a.splits)==(1,0) and len(a.bins)==len(a.old_bins)==2 and a.bound<a.old_bound
 assert b.reason=='exact_baseline_no_op'
def test_noop_plan_bit_exact():
 s=[[0,1,2,3],[0,1,2,3]];z=select([g(7),g(7)],s)
 c=[SimpleNamespace(positions=tuple(range(16)),electrodes=tuple(range(7)),gains=tuple(v[2] for v in g(7)),k=7,width=16,map_sha='a'*64) for _ in range(2)]
 h=np.zeros((2,128),dtype='f8');h[:,0:4]=.25
 a=make_plan(h,c,packet_pin='b'*64,policy_pin='c'*64);b=make_grouped(h,c,z,packet_pin='b'*64,policy_pin='c'*64)
 assert a==b
def test_actual_support_pinned():
 s=[list(range(8)),[0,1,2,3]];z=select([g(7),g(7)],s)
 c=[SimpleNamespace(positions=tuple(range(16)),electrodes=tuple(range(v.width)),gains=tuple(t[2] for t in g(v.width)),k=v.width,width=16,map_sha='a'*64) for v in z]
 h=np.zeros((2,128),dtype='f8');h[0,:8]=.3;h[1,:4]=.2
 p=make_grouped(h,c,z,packet_pin='b'*64,policy_pin='c'*64);assert verify_plan(p) and split_count([b.positions for b in p.batches[0]])==0
 h[0,8]=.2
 with pytest.raises(ValueError):make_grouped(h,c,z,packet_pin='b'*64,policy_pin='c'*64)
def test_random_noninferiority():
 rng=random.Random(274031)
 for _ in range(400):
  gains=[g(rng.randint(3,8)),g(rng.randint(3,8))];p=[[4*i+j for i in range(rng.randint(1,8)) for j in range(rng.randint(1,4))] for z in range(2)]
  for x in select(gains,p):
   assert len(x.bins)<=len(x.old_bins) and x.bound<=x.old_bound and x.splits<=x.old_splits

def test_current_live_guard_and_geometry_mutation():
 from experiments.knowledge_core_unification.yellow.y473.test_sparse_codec import tree
 from experiments.knowledge_core_unification.yellow.y548.grouped import fit_live,check_live
 t=(tree(set()),tree(set()));positions=(tuple(range(16)),)*2;h=np.zeros((2,128),dtype='f8');h[0,:8]=.3;h[1,:4]=.2
 cs,z=fit_live(t,positions,h);p=make_grouped(h,cs,z,packet_pin='b'*64,policy_pin='c'*64)
 assert check_live(t,positions,h,cs,z,p,packet_pin='b'*64,policy_pin='c'*64)
 t[0].w_syn[0,0]=4.
 with pytest.raises(ValueError,match='stale or forged'):check_live(t,positions,h,cs,z,p,packet_pin='b'*64,policy_pin='c'*64)
