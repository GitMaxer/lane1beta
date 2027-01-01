import numpy as np
import pytest
import torch
from score_once import colnorm,decision
def test_reuse_and_refusal():
 W=torch.tensor([[1.,-1.,0.],[0.,0.,1.]],dtype=torch.float32);b=torch.tensor([1.,0.]);d=torch.tensor([.1,0.]);wn=colnorm(W)
 for e in(1e-6,100.):
  a,s,c=decision(b,d,e,False,W,wn);aa,ss,cc=decision(b,d,e,False,W,wn,duplicate=True)
  assert torch.equal(a,aa)and torch.equal(s,ss) and c["allowed"]==cc["allowed"] and c["matmuls"]==(1 if c["allowed"]else 2)
def test_exact_tie():
 W=torch.zeros((2,3));b=torch.tensor([1.,0.]);d=torch.zeros(2);wn=colnorm(W)
 a,s,c=decision(b,d,0.,True,W,wn);assert c["allowed"]and not c["certified"] and c["matmuls"]==1
def test_nonfinite():
 W=torch.ones((2,3));b=torch.tensor([1.,float("nan")]);d=torch.zeros(2);wn=colnorm(W)
 with pytest.raises(ValueError):decision(b,d,0.,True,W,wn)
