import numpy as np
from transfer import certify
from experiments.knowledge_core_unification.yellow.y176.qualified_read.codec import upper_norm
def test_same_source_and_wrong():
 W=np.array([[1.,-1.,0.],[0.,0.,1.]],np.float32);a=np.array([1.,0.],np.float32);b=np.array([.99,0.],np.float32);wn=upper_norm(W.astype(np.float64),axis=0)
 r=certify(W,wn,a,b,a@W,0);assert r["tight_cert"] and int((b@W).argmax())==0
 assert not certify(W,wn,a,b,a@W,1)["source_correct"]
def test_drift_refuses():
 W=np.eye(2,dtype=np.float32);a=np.array([1.,0.],np.float32);b=np.array([0.,1.],np.float32);wn=upper_norm(W.astype(np.float64),axis=0)
 assert not certify(W,wn,a,b,a@W,0)["tight_cert"]
def test_common_mode_tightening():
 W=np.array([[100.,100.,1.],[1.,0.,0.]],np.float32);a=np.array([0.,1.],np.float32);b=np.array([0.,.99],np.float32);wn=upper_norm(W.astype(np.float64),axis=0)
 r=certify(W,wn,a,b,a@W,0);assert not r["individual_cert"]and r["tight_cert"]
