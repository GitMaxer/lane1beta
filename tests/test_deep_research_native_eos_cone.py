import pytest
import torch
from tools.probes.deep_research.native_eos_cone import cone_project


def test_orthant_projection_preserves_feasible_component():
    n=torch.tensor([[1.,0.],[0.,-1.]])
    d=torch.tensor([-2.,-3.]);x,r=cone_project(d,n)
    assert torch.equal(x,torch.tensor([0.,-3.]))
    assert x.norm()<=d.norm() and r['min_signed_delta']>=0
    assert torch.equal(d,torch.tensor([-2.,-3.]))


def test_opposed_roles_not_silently_discarded():
    n=torch.tensor([[1.,0.],[-1.,0.]])
    d=torch.tensor([1.,2.]);x,r=cone_project(d,n)
    assert torch.equal(x,torch.tensor([0.,2.]))
    assert (n@x).min()>=0


def test_nonorthogonal_constraints_and_norm_bound():
    gen=torch.Generator().manual_seed(7)
    for _ in range(12):
        n=torch.randn(6,5,generator=gen,dtype=torch.float64);d=torch.randn(5,generator=gen,dtype=torch.float64)
        x,r=cone_project(d,n)
        assert ((n/n.norm(dim=1,keepdim=True))@x).min()>=-1.1e-8
        assert x.norm()<=d.norm()+1e-9


def test_invalid_geometry():
    with pytest.raises(ValueError):cone_project(torch.ones(2),torch.zeros(1,2))
    with pytest.raises(ValueError):cone_project(torch.tensor([float('nan'),1.]),torch.ones(1,2))
    with pytest.raises(ValueError):cone_project(torch.ones(2),torch.ones(1,3))
