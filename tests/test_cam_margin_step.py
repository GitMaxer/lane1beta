"""Exact local CE margin gain math, physical ownership in native probe."""
import pytest,torch
from ziwago.research.cam_margin_step import local_gain

def test_local_margin_step_settles_and_caps():
    x=torch.tensor([1.,2.]);z=torch.tensor([0.,.2,-.1]);e=-torch.softmax(z,dim=0);e[0]+=1.
    a=local_gain(x,e,z,0,.1,mode="margin")
    out=z+a*x.square().sum()*e
    assert float((out-z).abs().max())<=.250001
    assert float(-torch.log_softmax(out,dim=0)[0])<float(-torch.log_softmax(z,dim=0)[0])
    z=torch.tensor([2.,0.,-1.]);e=-torch.softmax(z,dim=0);e[0]+=1.
    assert local_gain(x,e,z,0,.1,mode="margin")==0.

def test_exact_reachable_margin():
    x=torch.tensor([.5,.5]);z=torch.tensor([.20,.1,-.2]);e=-torch.softmax(z,dim=0);e[0]+=1.
    a=local_gain(x,e,z,0,1.,mode="margin");out=z+a*x.square().sum()*e
    assert float(out[0]-out[1:].max())==pytest.approx(.25,abs=1e-6)

def test_invalid_local_gain():
    with pytest.raises(ValueError):local_gain(torch.tensor([float("nan")]),torch.zeros(2),torch.zeros(2),0,.1,mode="margin")
