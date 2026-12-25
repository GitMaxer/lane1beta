from types import SimpleNamespace
import torch
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.grouped_external_cortex import LiftedPath,_pool_matrix

def test_lift_reproduces_group_matrix_and_bounds():
    s=GenesisSynapse(128,128,USSynapseCfg(sign='exc',density=.4),seed=7)
    s.pinned_block_mask=torch.zeros_like(s.mask)
    idx=torch.nonzero(s.mask)[0];s.pinned_block_mask[idx[0],idx[1]]=True
    p=LiftedPath([s],16,.1)
    with torch.no_grad():p.delta.normal_()
    cand=p.lift()[0]; lo,hi=s._slow_weight_bounds()
    assert torch.equal(cand[~s._mutable_weight_mask()],s.w_slow[~s._mutable_weight_mask()])
    assert ((cand[s.mask]>=lo-1e-7)&(cand[s.mask]<=hi+1e-7)).all()
    assert bool(((cand-s.w_slow).norm(dim=1)<=.1*s.w_slow.norm(dim=1)+1e-7).all())
    eff=(cand+s.w_fast)*s.mask*s.u_syn*s.stp_gain
    torch.testing.assert_close(_pool_matrix(eff.unsqueeze(0),16,16),p.matrix(),atol=2e-6,rtol=2e-5)
    p.matrix().square().sum().backward();assert p.delta.grad.abs().sum()>0

def test_native_connector_restriction_prolongation():
    from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
    from ziwago.cortex.grouped_external_cortex import connector_matrix
    owner=SparselyGatedCorticalMoE(3,128,64,seed=5)
    gen=torch.Generator().manual_seed(7)
    s=torch.rand(2,3,16,generator=gen)
    full=s.repeat(1,1,8)
    expected=torch.zeros_like(full)
    for (a,b),c in owner.inter_column_32x32.items():expected[:,b]+=c.forward(full[:,a])
    pooled=expected.reshape(2,3,8,16).mean(2)
    actual=torch.nn.functional.linear(s.reshape(2,-1),connector_matrix(owner,16)).reshape(2,3,16)
    torch.testing.assert_close(actual,pooled,atol=2e-6,rtol=2e-5)
