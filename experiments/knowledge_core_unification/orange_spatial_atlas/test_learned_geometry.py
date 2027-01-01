"""Numerical contracts, separate from actual source benchmark evidence."""
import numpy as np
import torch
from experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_learned_hierarchy import distances,sparse_step,batch_source
from experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_typed_rotation_atlas import transform

def test_poincare_stable_and_projected_sparse_step():
    a=torch.tensor([[.2,.1],[.3,.4]],requires_grad=True)
    b=a.detach().clone()
    d=distances(a,b,'poincare')
    assert torch.isfinite(d).all() and (d<.001).all()
    d.sum().backward();assert torch.isfinite(a.grad).all()
    x=torch.tensor([[.9,0.],[0.,.1],[.2,.3]])
    before=x[2].clone()
    g=torch.sparse_coo_tensor(torch.tensor([[0,1]]),torch.tensor([[-100.,0.],[0.,100.]]),x.shape)
    sparse_step(x,g,100.,'poincare')
    assert (x.norm(dim=1)<=.995001).all() and torch.equal(x[2],before)

def test_fit_negative_sampler_never_uses_observed_positive_or_self():
    fit=np.array([[0,1],[0,2],[1,2],[2,3]])
    p,q=next(batch_source(np.random.default_rng(42),fit,5,batch=10,k=16))
    assert set(zip(p,q[:,0]))==set(map(tuple,fit))
    assert all((a,b)not in set(map(tuple,fit)) and a!=b for a,row in zip(p,q[:,1:]) for b in row)

def test_local_rotor_norm_order_and_phase_commutation():
    rng=torch.Generator().manual_seed(7)
    x=torch.randn(11,64,generator=rng)
    r=torch.randn(11,32,generator=rng);s=torch.randn(11,32,generator=rng)
    for mode in ('phase','rotor'):
        u=transform(transform(x,r,mode),s,mode)
        v=transform(transform(x,s,mode),r,mode)
        assert torch.allclose(x.norm(dim=1),u.norm(dim=1),rtol=1e-6,atol=1e-6)
        if mode=='phase':assert torch.allclose(u,v,rtol=1e-5,atol=1e-5)
        else:assert (u-v).norm(dim=1).min()>1
