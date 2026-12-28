import torch,pytest
from ziwago.research.factor_resource_eligibility import FactorResourceEligibility
from ziwago.research.resource_eligibility import ResourceEligibility
from ziwago.core.synapse import GenesisSynapse
from ziwago.config import USSynapseCfg
def test_factor_native_parity_and_heterogeneous_refusal():
    syn=GenesisSynapse(6,4,USSynapseCfg(density=1.),seed=7);syn.externally_clocked=True;syn.learning_enabled=False
    a=ResourceEligibility(syn.mask);b=FactorResourceEligibility(syn.mask)
    for t in range(10):
        p=torch.full((6,),.2 if t<4 else 0.);u=syn.u_syn.clone();syn.advance_time(1.,s_pre=p,decay_weights=False,plasticity_enabled=False)
        a.step(u,syn.u_syn,p,p,1.,1.);b.step(u,syn.u_syn,p,p,1.,1.)
        assert torch.equal(a.e,b.e[None,:].expand_as(a.e))
    p=torch.ones(6);assert torch.equal(a.drive_jacobian(syn.w_slow,p),b.drive_jacobian(syn.w_slow,p))
    u=syn.u_syn.clone();u[0,0]=.4
    with pytest.raises(ValueError):b.step(u,syn.u_syn,p,p,1.,1.)
