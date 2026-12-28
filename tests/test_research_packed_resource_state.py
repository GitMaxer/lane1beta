import torch,pytest
from ziwago.research.packed_resource_state import PackedResourceState
from ziwago.core.synapse import GenesisSynapse
from ziwago.config import USSynapseCfg
def test_actual_native_packed_resource_tick_parity():
    s=GenesisSynapse(32,64,USSynapseCfg(density=.6),seed=7);s.externally_clocked=True;s.learning_enabled=False
    s.u_syn[0,0]=.123;a=PackedResourceState(s.u_syn,s.mask)
    g=torch.Generator().manual_seed(7)
    for t in range(50):
        p=torch.rand(32,generator=g) if t%2 else torch.zeros(32);dt=(1.,.1,16.,1e-7)[t%4];gln=(1.,2.,.01)[t%3];s.glutamine_rate=gln
        s.advance_time(dt,s_pre=p,decay_weights=False,plasticity_enabled=False)
        a.step(p,dt,gln,s.mask)
        assert torch.equal(s.u_syn.view(torch.int32),a.materialize(s.mask).view(torch.int32))
    with pytest.raises(ValueError):a.step(torch.zeros(32),1.,1.,~s.mask)

def test_packed_direct_drive_after_actual_clock():
    s=GenesisSynapse(32,64,USSynapseCfg(density=.6),seed=7);s.externally_clocked=True;s.learning_enabled=False
    a=PackedResourceState(s.u_syn,s.mask);g=torch.Generator().manual_seed(7)
    for t in range(10):
        p=torch.rand(32,generator=g);x=p[None]
        assert torch.equal(a.drive(x,s.w_slow,s.w_fast,s.mask,s.stp_gain),s.drive(x))
        s.advance_time(1.,s_pre=p,decay_weights=False,plasticity_enabled=False)
        a.step(p,1.,1.,s.mask)

def test_regulation_matches_native_scalar_operators():
    s=GenesisSynapse(32,64,USSynapseCfg(density=.6),seed=7);s.u_syn[0,0]=.123;a=PackedResourceState(s.u_syn,s.mask)
    for mode,f in (("depression",.97),("potentiation",.012),("hold",0.)):
        if mode=="depression":s.u_syn.mul_(f).clamp_(.05,1.)
        if mode=="potentiation":s.u_syn=(s.u_syn+f).clamp(max=1.)
        a.regulate(mode,f,s.mask)
        assert torch.equal(a.materialize(s.mask).view(torch.int32),s.u_syn.view(torch.int32))
