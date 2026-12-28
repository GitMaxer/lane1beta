import torch
from ziwago.research.resource_eligibility import ResourceEligibility
from ziwago.core.synapse import GenesisSynapse
from ziwago.config import USSynapseCfg
def test_resource_local_derivative_against_real_native_finite_difference():
    syn=GenesisSynapse(3,2,USSynapseCfg(density=1.),seed=7);syn.externally_clocked=True;syn.learning_enabled=False
    def run(g,track=False):
        syn.u_syn.fill_(1.);e=ResourceEligibility(syn.mask)
        for t in range(6):
            base=torch.tensor([.2,.3,.1]) if t<2 else torch.zeros(3);pre=base*g
            before=syn.u_syn.clone();syn.advance_time(1.,s_pre=pre,decay_weights=False,plasticity_enabled=False)
            if track:e.step(before,syn.u_syn,pre,base,1.,1.)
        probe=torch.ones(3);return syn.drive(probe[None])[0].clone(),e.drive_jacobian(syn.w_slow,probe)
    y,j=run(1.,True);a,_=run(1.001);b,_=run(.999)
    assert torch.allclose((a-b).double()/.002,j.sum(1),atol=2e-4,rtol=.02)
