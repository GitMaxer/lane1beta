import torch
import pytest
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.research.local_packed_resource_executor import LocalPackedResourceExecutor
@pytest.mark.parametrize("direct",[False,True])
def test_actual_native_clock_resource_substitution_and_stale_refusal(direct):
    a=GenesisSynapse(32,64,USSynapseCfg(density=.3),seed=7);b=GenesisSynapse(32,64,USSynapseCfg(density=.3),seed=7)
    for s in (a,b):s.externally_clocked=True;s.learning_enabled=False;s.glutamine_rate=4.
    c=LocalPackedResourceExecutor(b,direct_buffer=direct);g=torch.Generator().manual_seed(7)
    for i in range(24):
        p=torch.rand(32,generator=g);q=torch.rand(64,generator=g);dt=(1.,.1,1e-7)[i%3]
        a.advance_time(dt,s_pre=p,s_post=q,decay_weights=False,plasticity_enabled=False,spend_resource=i%2==0)
        c.advance(dt,p,q,spend=i%2==0)
        for k in ("u_syn","z_pre","z_post","r_pre","r_err","w_slow","w_fast"):
            assert torch.equal(getattr(a,k).view(torch.int32),getattr(b,k).view(torch.int32))
    b.u_syn.add_(.01)
    with pytest.raises(ValueError):c.advance(1.,p,q)
