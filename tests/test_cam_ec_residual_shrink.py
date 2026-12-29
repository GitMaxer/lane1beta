import torch
import pytest
from ziwago.research.cam_ec_residual_shrink import fit_shrink,normalized

def test_learned_nullspace_and_energy():
    g=torch.Generator().manual_seed(7)
    W=torch.eye(16,dtype=torch.float32)
    prefix=torch.randn(4,16,generator=g)
    variants=prefix.repeat(3,1)+.3*torch.randn(12,16,generator=g)
    owners=tuple(range(4))*3
    a,ra=fit_shrink(W,prefix,variants,owners,mode="learned")
    b,rb=fit_shrink(W,prefix,variants,owners,mode="random",seed=2)
    c,rc=fit_shrink(W,prefix,variants,owners,mode="isotropic")
    X=normalized(prefix);r=normalized(variants)-X[list(owners)]
    for v,record in ((a,ra),(b,rb),(c,rc)):
        assert float(((v-W).double()@X.T).abs().max())<2e-5
        assert record["selected_rank"]==6
    assert float((r@a.double().T).square().sum())<=float((r@b.double().T).square().sum())+1e-5
    assert abs(ra["delta_norm"]-rc["delta_norm"])<1e-6

def test_native_exact_and_full_span():
    W=torch.randn(8,8,generator=torch.Generator().manual_seed(9))
    x=torch.eye(8);z=x.clone()
    for mode in ("native","learned","full","random","isotropic"):
        new,r=fit_shrink(W,x,z,tuple(range(8)),mode=mode)
        assert torch.equal(W,new) and r["applied_rank"]==0

def test_invalid_manifest_shape_and_overflow():
    W=torch.eye(8);x=torch.eye(8)
    with pytest.raises(ValueError):fit_shrink(W,x,x,(0,),mode="learned")
    with pytest.raises(ValueError):fit_shrink(W,x,x*1e30,tuple(range(8)),mode="learned")
