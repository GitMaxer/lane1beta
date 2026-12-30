import numpy as np
from tight import bounds
from experiments.knowledge_core_unification.yellow.y159.packed_bank import upper_norm
def test_per_rival_refinement():
 W=np.array([[1.,.999,0.],[0.,0.,1000.]],np.float32);b=np.array([1.,0.],np.float32);d=np.zeros(2,np.float32);z=b+d;s=z@W;wn=upper_norm(W.astype(np.float64),axis=0)
 r=bounds(b,d,.0001,z,s,W,wn)
 assert not r["global_cert"]and r["tight_cert"] and r["winner"]==0
def test_tie_refuses():
 W=np.ones((2,3),np.float32);b=np.ones(2,np.float32);d=np.zeros(2,np.float32);z=b+d;s=z@W;wn=upper_norm(W.astype(np.float64),axis=0)
 r=bounds(b,d,0.,z,s,W,wn);assert not r["tight_cert"]and r["remaining_rivals"]==2
def test_common_mode_difference():
 W=np.array([[100.,100.,1.],[1.,0.,0.]],np.float32);b=np.array([0.,1.],np.float32);d=np.zeros(2,np.float32);z=b+d;s=z@W;wn=upper_norm(W.astype(np.float64),axis=0)
 r=bounds(b,d,.009,z,s,W,wn);assert not r["individual_cert"]and r["tight_cert"] and r["refined_rivals"]==1
