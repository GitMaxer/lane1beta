import torch
import pytest
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.research.compact_only_synapse import CompactOnlySynapse
def test_actual_compact_only_native_clock_and_drive():
    a=GenesisSynapse(32,64,USSynapseCfg(density=.3),seed=7);b=GenesisSynapse(32,64,USSynapseCfg(density=.3),seed=7)
    for s in (a,b):s.externally_clocked=True;s.learning_enabled=False;s.glutamine_rate=4.
    c=CompactOnlySynapse(b);g=torch.Generator().manual_seed(7);assert not hasattr(b,"u_syn")
    for i in range(24):
        p=torch.rand(32,generator=g);q=torch.rand(64,generator=g);dt=(1.,.1,1e-7)[i%3]
        assert torch.equal(a.drive(p[None]).view(torch.int32),b.drive(p[None]).view(torch.int32))
        a.advance_time(dt,s_pre=p,s_post=q,decay_weights=False,plasticity_enabled=False,spend_resource=i%2==0);c.advance(dt,p,q,spend=i%2==0)
        assert not hasattr(b,"u_syn")
        assert torch.equal(a.u_syn.view(torch.int32),c.audit_resource().view(torch.int32))
        assert torch.equal(a.z_pre,b.z_pre)
    c.close();assert torch.equal(a.u_syn,b.u_syn)
    with pytest.raises(ValueError):c.advance(1.,p,q)
