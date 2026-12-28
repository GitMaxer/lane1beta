import torch
from ziwago.research.joint_resource_eligibility import JointResourceEligibility,damped_update
from ziwago.core.synapse import GenesisSynapse
from ziwago.config import USSynapseCfg
def test_joint_fd_and_damped_step():
    def run(theta,track):
        s=GenesisSynapse(3,2,USSynapseCfg(density=1.),seed=7);s.externally_clocked=True;s.learning_enabled=False;e=JointResourceEligibility(s.mask,(0,1))
        for t in range(10):
            base=torch.tensor([.2,.3,.1]);p=base.clone();active=t<6
            if active:p[:2]*=theta[:2]
            s.glutamine_rate=float(theta[-1]) if active else 1.;before=s.u_syn.clone();s.advance_time(1.,s_pre=p,decay_weights=False,plasticity_enabled=False)
            if track:e.step(before,s.u_syn,p,base if active else torch.zeros(3),1.,s.glutamine_rate,float(active))
        probe=torch.ones(3);return s.drive(probe[None])[0].clone(),e.jacobian(s.w_slow,probe)
    t=torch.tensor([.9,1.1,2.]);y,j=run(t,True)
    for k in range(3):
        q=torch.zeros(3);q[k]=.001 if k<2 else .01
        a,_=run(t+q,False);b,_=run(t-q,False)
        assert torch.allclose((a-b).double()/(2*q[k]),j[:,k],atol=2e-4,rtol=.03)
    o,r=damped_update(torch.ones(3),torch.eye(3),torch.tensor([.1,-.1,-1.]))
    assert o[0]<1 and o[1]>1 and o[2]>1 and r["rank"]==3
