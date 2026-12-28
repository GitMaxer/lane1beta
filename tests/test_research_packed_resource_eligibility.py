import torch
from ziwago.research.packed_resource_eligibility import PackedGainEligibility
from ziwago.research.packed_resource_state import PackedResourceState
from ziwago.research.resource_eligibility import ResourceEligibility
from ziwago.research.packed_resource_topology import rebind_after_resets
from ziwago.core.synapse import GenesisSynapse
from ziwago.config import USSynapseCfg
def test_exact_packed_trace_with_real_native_resource_and_reset():
    s=GenesisSynapse(8,16,USSynapseCfg(density=1.),seed=7);s.externally_clocked=True;s.learning_enabled=False
    a=PackedResourceState(s.u_syn,s.mask);p=PackedGainEligibility(s.mask);d=ResourceEligibility(s.mask)
    g=torch.Generator().manual_seed(7)
    for t in range(20):
        x=torch.rand(8,generator=g)*.3;before=s.u_syn.clone();p.step(a,x,x,1.,1.,s.mask);a.step(x,1.,1.,s.mask);s.advance_time(1.,s_pre=x,decay_weights=False,plasticity_enabled=False)
        d.step(before,s.u_syn,x,x,1.,1.)
        assert torch.equal(d.e,p.materialize(s.mask))
        if t==8:
            old=s.mask.clone();ix=torch.tensor([1,18,24]);s.u_syn.flatten()[ix]=1.
            rebind_after_resets(a,old,s.mask,ix);p.rebind(old,s.mask,ix);d.e.flatten()[ix]=0
    q=torch.rand(8,generator=g);assert torch.equal(p.drive_jacobian(s.w_slow,q,s.mask),d.drive_jacobian(s.w_slow,q))
