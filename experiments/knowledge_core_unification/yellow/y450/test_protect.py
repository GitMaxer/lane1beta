import numpy as np
import torch
from .protect import basis,project,errors

def test_exact_old_nullspace_nonunit():
 rng=np.random.default_rng(42);x=rng.normal(size=(4,16))*5;a=torch.from_numpy(rng.normal(size=(16,25)).astype('f4'));b=a+torch.from_numpy(rng.normal(size=a.shape).astype('f4'));u,_=basis(x);q,r=project(a,b,u,block=3);assert r['projected_norm']<=r['raw_norm'] and errors(x,a,q)['max_logit_drift']<2e-5

def test_repeated_nonunit_direction():
 x=np.array([[3.,0,0],[6.,0,0]]);a=torch.zeros((3,4));b=torch.arange(12.).reshape(3,4).float();u,s=basis(x);q,_=project(a,b,u);assert u.shape==(3,1) and torch.equal(q[0],a[0]) and torch.equal(q[1:],b[1:])
