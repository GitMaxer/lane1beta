import hashlib,torch,pytest
from ziwago.research.resource_drive_plan import ResourceDrivePlan
from ziwago.research.resource_column_archive import pack
from ziwago.core.synapse import GenesisSynapse
from ziwago.config import USSynapseCfg
def test_exact_native_drive_factor_and_exception():
    a=GenesisSynapse(32,64,USSynapseCfg(density=.6),seed=7);a.externally_clocked=True;a.learning_enabled=False
    a.advance_time(s_pre=torch.full((32,),.2),decay_weights=False,plasticity_enabled=False)
    ij=a.mask.nonzero()[0];a.u_syn[ij[0],ij[1]]=1.
    b=pack(a.u_syn,a.mask,modal=True);p=ResourceDrivePlan(b,a.mask,hashlib.sha256(b).hexdigest())
    assert torch.equal(p.weight(a.w_slow,a.w_fast,a.mask,a.stp_gain).view(torch.int32),a._effective_weight().view(torch.int32))
    for x in (torch.ones(4,32),torch.zeros(4,32),torch.nn.functional.one_hot(torch.arange(4),32).float()):
        assert torch.equal(p.drive(x,a.w_slow,a.w_fast,a.mask,a.stp_gain),a.drive(x))
    with pytest.raises(ValueError):p.weight(a.w_slow,a.w_fast,~a.mask,a.stp_gain)
