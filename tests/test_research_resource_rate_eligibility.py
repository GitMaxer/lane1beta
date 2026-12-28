import torch
from ziwago.research.resource_rate_eligibility import ResourceRateEligibility
from ziwago.core.synapse import GenesisSynapse
from ziwago.config import USSynapseCfg
def test_actual_native_rate_fd():
    def run(g,track=False):
        syn=GenesisSynapse(3,2,USSynapseCfg(density=1.),seed=7);syn.externally_clocked=True;syn.learning_enabled=False;e=ResourceRateEligibility(syn.mask)
        for t in range(10):
            p=torch.tensor([.3,.2,.1]);syn.glutamine_rate=g if 2<=t<8 else 1.;before=syn.u_syn.clone();syn.advance_time(1.,s_pre=p,decay_weights=False,plasticity_enabled=False)
            if track:e.step(before,syn.u_syn,p,1.,syn.glutamine_rate,float(2<=t<8))
        probe=torch.ones(3);return syn.drive(probe[None])[0].clone(),e.drive_jacobian(syn.w_slow,probe)
    y,j=run(2.,True);a,_=run(2.01);b,_=run(1.99);assert torch.allclose((a-b).double()/.02,j,atol=2e-5,rtol=.02)
