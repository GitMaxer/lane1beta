import numpy as np
from experiments.knowledge_core_unification.yellow.y565.test_learn import frame
from experiments.knowledge_core_unification.yellow.y566.cover import *
def test_each_observed_window_not_total_rate():
 masks=[(1,0,1,0),(0,1,0,1),(0,1,0,1)]
 ws=windows(masks)
 assert dominates((1,1,1,1),(1,1,1,1),ws)
 assert not dominates((0,2,0,2),(1,1,1,1),ws)
 assert (1,2,1,2) in ws
def test_robust_control_preserves_complementary_coverage():
 frames=[frame(i+1,m) for i,m in enumerate([5,0,0,5,10,10,0,10])]
 x=np.zeros((64,4),bool);x[[1,8,17,33]]=True
 r=select(x,(7,)*4,(True,)*4,'a'*64,frames)
 assert r['demand']==r['baseline_demand']==(1,1,1,1) and not r['changed']
 assert r['rejected_demands']>0 and not r['physical_authority']
def test_safety_and_immutable_support_tie():
 frames=[frame(i+1,12) for i in range(8)]
 x=np.zeros((64,4),bool);x[[1,8]]=True
 r=select(x,(7,)*4,(True,True,False,True),'a'*64,frames)
 # The geometry is at least as good in every actually observed past
 # window, but no guarantee for a never observed complementary regime.
 assert 2 not in r['assignment'] and r['admitted']>0 and not r['physical_authority']
