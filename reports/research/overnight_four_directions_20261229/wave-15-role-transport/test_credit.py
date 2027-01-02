import torch,pytest
from credit import project_eos
from restricted import restricted_fit

def test_local_role_projection_exact():
    p=torch.tensor([1.,2.,3.,4.]);x=torch.tensor([3.,1.,0.,1.])
    y,applied=project_eos(x,p);assert applied
    assert abs(float(y.double()@p.double()))<1e-6
    assert y.norm()<=x.norm()
def test_no_projection_negative_or_empty():
    x=torch.tensor([1.,2.,3.]);p=-x
    y,applied=project_eos(x,p);assert not applied and torch.equal(y,x)
    y,applied=project_eos(x,torch.zeros_like(x));assert not applied and torch.equal(y,x)
def test_equal_direction_zero_not_renormalized():
    x=torch.tensor([1.,2.,3.]);y,applied=project_eos(x,x)
    assert applied and not y.count_nonzero()
def test_rank_one_update_preserves_previous_logits():
    x=torch.tensor([1.,2.,3.,4.]);p=torch.tensor([1.,0.,1.,1.]);w=torch.zeros(4,3);e=torch.tensor([.1,-.4,.3])
    z,ok=project_eos(x,p);assert ok
    before=p@w;w.add_(torch.outer(z,e),alpha=.2);assert torch.allclose(before,p@w,atol=1e-7)
def test_invalid_geometry():
    with pytest.raises(ValueError):project_eos(torch.ones(3),torch.ones(2))
    with pytest.raises(ValueError):project_eos(torch.tensor([float('nan')]),torch.ones(1))
def test_full_vs_subset_center_common_mode():
    g=torch.Generator().manual_seed(7);x=torch.randn(24,16,generator=g);y=torch.tensor([1,2,3]*8);a,b=restricted_fit(x,y,[1,2,3],50257)
    delta=a-b;assert torch.allclose(delta[:,0],delta[:,1],atol=1e-6) and torch.allclose(delta[:,0],delta[:,2],atol=1e-6)
    assert torch.allclose(a[:,0]-a[:,1],b[:,0]-b[:,1],atol=1e-6)
def test_partial_preserves_exact_remaining_dot_fraction():
    p=torch.tensor([1.,2.,3.,4.]);x=torch.tensor([3.,1.,0.,1.])
    y,ok=project_eos(x,p,alpha=.75);assert ok
    assert torch.allclose(y@p,.25*(x@p),atol=1e-6)
def test_current_restoration_bounded_and_orthogonal():
    p=torch.tensor([1.,0.]);x=torch.tensor([1.,1.]);y,ok=project_eos(x,p,restore_current=True)
    assert ok and float(y@p)==0 and torch.allclose(y@x,x@x)
    p=torch.tensor([1.,0.]);x=torch.tensor([1.,.01]);y,ok=project_eos(x,p,restore_current=True,cap=2.5)
    assert ok and float(y@p)==0 and torch.allclose(y,torch.tensor([0.,.025]))
