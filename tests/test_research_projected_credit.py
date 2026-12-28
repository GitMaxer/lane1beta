import torch
import pytest
from ziwago.research.projected_credit import fit_presynaptic_basis,dct_basis,ProjectedCreditBank
from ziwago.research.cascading_credit import CreditTraceBank


def test_pca_full_rank_and_dominant_train_axis():
    a=torch.tensor([[1.,0.,0.],[2.,0.,0.]])
    u,s=fit_presynaptic_basis([a],1)
    assert torch.equal(u,torch.tensor([[1.],[0.],[0.]]))
    assert torch.equal(s,torch.tensor([5.,0.,0.],dtype=torch.float64))
    assert torch.allclose(dct_basis(8,8).T@dct_basis(8,8),torch.eye(8),atol=1e-6)


@pytest.mark.parametrize("mode",["parallel","cascade"])
def test_full_rank_identity_matches_independent_fp64(mode):
    p=ProjectedCreditBank(torch.eye(4),3,mode=mode)
    ref=CreditTraceBank((3,4),mode=mode,taus=(16.,) if mode=="cascade" else (4.,12.,32.,96.,256.))
    g=torch.Generator().manual_seed(7)
    for t in (1,13,39):
        delta=torch.randn(3,4,generator=g)
        p.update(t,delta);ref.update(t,delta)
    p.update(128);ref.update(128)
    mask=torch.ones(3,4,dtype=torch.bool);mask[0,0]=False
    assert torch.allclose(p.decode_channels(mask).double(),ref.state*mask,rtol=2e-6,atol=2e-7)
    assert p.bytes()["dynamic"]==5*3*4*4


def test_lowrank_mask_and_atomic_rejection():
    b=ProjectedCreditBank(dct_basis(8,1),8)
    b.update(1,torch.eye(8))
    old=b.state.clone()
    with pytest.raises(ValueError):b.update(1,torch.ones(8,8))
    assert torch.equal(old,b.state)
    mask=torch.eye(8,dtype=torch.bool)
    assert not b.decode_channels(mask)[:,~mask].count_nonzero()
    assert b.bytes()=={"dynamic":160,"basis":32}
    with pytest.raises(ValueError):ProjectedCreditBank(torch.ones(8,1),8)


def test_implicit_identity_has_no_persisted_basis():
    b=ProjectedCreditBank(torch.eye(4),3,implicit_identity=True)
    b.update(1,torch.ones(3,4))
    assert b.basis is None and b.bytes()=={"dynamic":240,"basis":0}
    assert torch.equal(b.decode_channels(torch.ones(3,4,dtype=torch.bool)),b.state)
    with pytest.raises(ValueError):
        ProjectedCreditBank(dct_basis(4,4),3,implicit_identity=True)
