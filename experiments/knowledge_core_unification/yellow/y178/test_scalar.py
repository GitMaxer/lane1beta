import hashlib
import numpy as np
import pytest
import torch
from qualified_read import Binding,SourcePair,calibrate,calibrate_bank
from qualified_read.score import raw_sha
def pair(i,x,y,target):
 b=Binding(i,str(i),hashlib.sha256(y.tobytes()).hexdigest(),"2"*64);return SourcePair(b,target,x,y)
def test_scalar_and_exact_tie():
 W=np.zeros((516,3),np.float32);W[0,0]=1;W[0,1]=-1
 x=np.zeros(516,np.float32);x[0]=1;y=np.zeros(516,np.float32)
 p=[pair(1,x,y,0),pair(2,y,y,0)]
 q,a,m,n=calibrate(W,p,block=2);assert a.tolist()==[1.,0.]and np.array_equal(q[0],x)and not q[1].any()
 qq,aa,mm,_=calibrate(W,p,block=3,direct=True);assert np.array_equal(q,qq)and np.array_equal(a,aa)and np.allclose(m,mm)
def test_source_digest_and_wrong_target():
 W=np.zeros((516,3),np.float32);x=np.zeros(516,np.float32);p=pair(1,x,x,0)
 with pytest.raises(ValueError):calibrate(W,[SourcePair(p.binding,0,x,x+1)])
 with pytest.raises(ValueError):calibrate(W,[SourcePair(p.binding,3,x,x)])
def test_zero_bank_exactness():
 W=torch.zeros((516,3));x=np.zeros(516,np.float32);x[0]=-0.;p=pair(1,x,x,0);o=object();rev=raw_sha(W)
 bank,r,n=calibrate_bank(o,W,rev,(1,),[p]);v,e,exact=bank.lookup(o,rev,(1,),p.binding);assert exact and e==0 and not v.any();bank.close()
