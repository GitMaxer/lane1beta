import torch
import pytest
from ziwago.research.cam_ca3_mode_deflation import projected_operator

def fixture():
    g=torch.Generator().manual_seed(7)
    codes=torch.where(torch.rand(6,16,generator=g)>.7,1.,-1.)
    W=codes.T@codes/16;W.fill_diagonal_(0.)
    return W,codes

def test_structure_norm_and_gain_control():
    W,codes=fixture();p,r=projected_operator(W,codes,mode="principal")
    g,gr=projected_operator(W,codes,mode="gain_matched")
    assert torch.equal(p,p.T) and bool((p.diag()==0).all())
    assert abs(r["effective_norm"]-gr["effective_norm"])<1e-6
    assert abs(r["q_rayleigh_after"])<abs(r["q_rayleigh_before"])
    assert gr["gain_match"]==r["gain_match"]
    assert torch.equal(projected_operator(W,codes,mode="native")[0],W)

def test_mean_and_random_are_distinct():
    W,codes=fixture()
    a,ar=projected_operator(W,codes,mode="writer_mean")
    b,br=projected_operator(W,codes,mode="random",seed=4)
    assert abs(ar["mean_alignment"]-1)<1e-12
    assert not torch.equal(a,b)

def test_malformed_rejected():
    W,codes=fixture()
    with pytest.raises(ValueError):projected_operator(W,codes*0,mode="principal")
