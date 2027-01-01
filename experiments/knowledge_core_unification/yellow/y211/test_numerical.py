import numpy as np
import torch
from numerical import columns,certify
def test_actual_rank_one_error():
 rng=np.random.default_rng(42);W=rng.normal(size=(64,101)).astype(np.float32);z=rng.normal(size=64).astype(np.float32);e=rng.normal(size=101).astype(np.float32);Q=rng.normal(size=(5,64));g=.0423
 err=columns(W,z,e,g,Q);S=Q@W.astype(np.float64);D=g*np.outer(Q@z.astype(np.float64),e.astype(np.float64))
 v=torch.from_numpy(W.copy());v.add_(torch.outer(torch.from_numpy(z),torch.from_numpy(e)),alpha=g);a=Q@v.numpy().astype(np.float64)
 assert np.all(np.abs(a-(S+D))<=err)
 y=np.argmax(S+D,axis=1);f=np.zeros(5);el=np.ones(5,bool);r=certify(S,D,y,f,el,err);assert r["tolerant"]
def test_signed_zero_and_tiny():
 W=np.zeros((4,3),np.float32);x=np.array([0.,-0.,1e-30,1e-20],np.float32);e=np.array([0.,1e-30,-1e-20],np.float32);Q=np.ones((1,4));assert np.all(columns(W,x,e,1.,Q)>0)
