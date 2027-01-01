import itertools
from fractions import Fraction as F
from dataclasses import replace
import numpy as np,pytest
from experiments.knowledge_core_unification.yellow.y485.online import pack
from experiments.knowledge_core_unification.yellow.y565.learn import *
def frame(t,mask):
 sp=np.zeros((4,1,128),'f4');src=np.full((1,128),-1,'i8')
 act=[z for z in range(4) if mask&(1<<z)]
 for z in act:sp[z,0,z]=1;src[0,z]=z
 return dict(tick=t,active=act or [0],spikes=pack(sp),source=pack(src))
def test_exact_wait():
 # One zone, Bernoulli 1/2, two obligations -> exact expected 4 ticks.
 dist=tuple(F(1,2) if m in (0,1) else F(0) for m in MASKS)
 assert expectation((2,0,0,0),dist)==4
 # Perfect coactivation vs alternating mutually exclusive masks.
 same=tuple(F(1,2) if m in (0,3) else F(0) for m in MASKS)
 exclusive=tuple(F(1,2) if m in (1,2) else F(0) for m in MASKS)
 assert expectation((1,1,0,0),same)==2 and expectation((1,1,0,0),exclusive)==3
def test_observed_only_and_fast_state():
 h=begin('a'*64,10)
 for i,mask in enumerate([1,1,1,1,8,8,8]):h=observe(h,h.owner,frame(10+i,mask),kind='committed')
 assert distribution(h,'fast')[MASKS.index(8)]>distribution(h,'slow')[MASKS.index(8)]
 assert sum(distribution(h,'mix'))==1
 with pytest.raises(ValueError):observe(h,h.owner,frame(17,8),kind='speculative')
 with pytest.raises(ValueError):observe(h,'b'*64,frame(17,8),kind='committed')
 with pytest.raises(ValueError):observe(h,h.owner,frame(16,8),kind='committed')
 with pytest.raises(ValueError):distribution(replace(h,observations=0),'fast')
def test_geometry_rank_same_support_and_correlation():
 h=begin('a'*64,1)
 for i in range(8):h=observe(h,h.owner,frame(i+1,12),kind='committed')
 x=np.zeros((64,4),bool);x[[1,8]]=True
 r=select(x,(7,)*4,(True,)*4,h,'mix');assert r['status']=='detached_hypothesis' and set(r['assignment'])=={2,3} and not r['physical_authority']
 assert replay_opportunity(r['demand'],[frame(9,12)])['complete_tick']==1
 assert replay_opportunity(r['baseline_demand'],[frame(9,12)])['complete_tick'] is None
 r=select(x,(7,)*4,(True,True,False,True),h,'mix');assert 2 not in r['assignment']
def test_dp_bellman_exact_oracle():
 h=begin('a'*64,1)
 for i,mask in enumerate([0,1,3,4,8,12,10,5]):h=observe(h,h.owner,frame(i+1,mask),kind='committed')
 d=distribution(h,'mix')
 for n in itertools.product(range(3),repeat=4):
  if not any(n):continue
  e=expectation(n,d);assert e==1+sum(p*expectation(decrement(n,m),d) for m,p in zip(MASKS,d))
