import pytest
import torch
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.research.pdsr_lazy_projection import PDSRLazyProjection
@pytest.mark.parametrize("telemetry",[False,True])
def test_actual_pdsr_lazy_projection(telemetry):
    a=GenesisSynapse(128,96,USSynapseCfg(density=.6),seed=7);b=GenesisSynapse(128,96,USSynapseCfg(density=.6),seed=7)
    for s in (a,b):
        s.enable_block_sparse=True;s.collect_telemetry=telemetry
        s.u_syn[2,3]=.42
    o=PDSRLazyProjection(b)
    for n in (0,1,7,128):
        p=torch.zeros(2,128);p[:,:n]=.8
        hint=torch.zeros(2,96);hint[0,:32]=-1.;hint[1,32:64]=-1.
        aa,ga=a.drive(p,hint,return_transmission_gate=True);bb,gb=o.drive(p,hint,return_transmission_gate=True)
        assert torch.equal(aa.view(torch.int32),bb.view(torch.int32))
        assert all(torch.equal(x,y) for x,y in zip(ga,gb))
        if n:assert torch.equal(a.borrow_drive_weight().view(torch.int32),o.borrow().view(torch.int32))
        else:
            with pytest.raises(RuntimeError):o.borrow()
        o.invalidate()
        with pytest.raises(RuntimeError):o.borrow()
    assert o.positions<o.full_positions

def test_selected_contact_rows_native_consumer():
    from ziwago.research.pdsr_lazy_projection import contact_view
    from ziwago.cortex.cell_contacts import spike_contacts
    a=GenesisSynapse(128,96,USSynapseCfg(density=.6),seed=7);b=GenesisSynapse(128,96,USSynapseCfg(density=.6),seed=7)
    for s in (a,b):s.enable_block_sparse=True;s.collect_telemetry=True
    p=torch.zeros(1,128);p[:,:7]=.8
    aa,ga=a.drive(p,return_transmission_gate=True);o=PDSRLazyProjection(b);bb,gb=o.drive(p,return_transmission_gate=True)
    spikes=torch.ones_like(aa);v=contact_view(o);ra=spike_contacts(p,spikes,a.borrow_drive_weight(),aa,ga);rb=spike_contacts(p,spikes,v,bb,gb)
    assert all(torch.equal(x,y) for x,y in zip(ra,rb))
    assert o.contact_borrows==1 and o.materializations==0
    o.invalidate()
    with pytest.raises(RuntimeError):v.index_select(0,torch.tensor([0]))
