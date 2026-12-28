import pytest
import torch
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.research.compact_only_synapse import CompactOnlySynapse
from ziwago.research.active_drive_borrow import ActiveDriveBorrow

@pytest.mark.parametrize("compact",[False,True])
def test_native_lazy_borrow_receipt(compact):
    a=GenesisSynapse(128,64,USSynapseCfg(density=.6),seed=7);b=GenesisSynapse(128,64,USSynapseCfg(density=.6),seed=7)
    for s in (a,b):
        s.externally_clocked=True;s.learning_enabled=False;s.glutamine_rate=16.
        i,j=s.mask.nonzero()[0];s.u_syn[i,j]=.42
    o=CompactOnlySynapse(b) if compact else None
    d=ActiveDriveBorrow(b,o)
    with pytest.raises(RuntimeError):d.borrow()
    for n in (0,1,7,128):
        p=torch.zeros(1,128);p[:,:n]=.8
        ref=a.drive(p);out=d.drive(p)
        assert torch.equal(ref.view(torch.int32),out.view(torch.int32))
        w=d.borrow();assert torch.equal(w.view(torch.int32),a.borrow_drive_weight().view(torch.int32))
        assert w.data_ptr()==d.borrow().data_ptr()
        if compact:d.advance(1.,p[0])
        else:d.advance(1.,s_pre=p[0],decay_weights=False,plasticity_enabled=False)
        a.advance_time(1.,s_pre=p[0],decay_weights=False,plasticity_enabled=False)
        with pytest.raises(RuntimeError):d.borrow()
    d.drive(p);b.w_slow.add_(.01)
    with pytest.raises(RuntimeError):d.borrow()
    d.drive(p);d.borrow().zero_()
    with pytest.raises(RuntimeError):d.borrow()
    d.close()
    with pytest.raises(RuntimeError):d.borrow()
    if o:o.close()
