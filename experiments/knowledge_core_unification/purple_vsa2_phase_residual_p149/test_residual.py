import torch
from .residual import Residual

def test_opposite_past_only():
    x=torch.tensor([1.,1.,0.]);y=torch.tensor([2.,0.,0.]);r=Residual('opposite')
    assert torch.equal(r.credit(y,'eos'),y);assert torch.equal(r.credit(y,'eos'),y)
    z=r.credit(x,'content');assert abs(float(z[0]))<1e-6 and torch.allclose(x.norm(),z.norm())
    assert r.records[-1]['previous']==2 and r.records[-1]['applied']

def test_collinear_uses_original():
    x=torch.tensor([1.,0.]);r=Residual('opposite');r.credit(x,'eos');r.credit(x,'eos');assert torch.equal(r.credit(x,'content'),x);assert not r.records[-1]['applied']
