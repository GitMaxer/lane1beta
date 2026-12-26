"""Lossless optional compact historical plateau receipt and exact restore."""
import pytest
import torch

from ziwago.organism.trainer_handoff import data_sha256
from test_wave35_historical_dendritic_credit import owner, step, receipt, sha


def project_to_v1(m):
    """Test-only projection of explicitly new metadata, with exact FP32 decode."""
    saved = [(c._trace_ring, getattr(c,"branch_credit_bool_enabled",None),
              hasattr(c,"branch_credit_bool_enabled")) for c in m.columns]
    try:
        for c,(ring,_,present) in zip(m.columns,saved):
            vals=[]
            for trace in ring:
                if trace is None or trace[8][0]=="branch-credit-v1":
                    vals.append(trace)
                    continue
                tag,tick,act,on,sst=trace[8]
                assert tag=="branch-credit-v2-bool" and on.dtype==torch.bool
                vals.append(trace[:8]+(("branch-credit-v1",tick,act,on.float(),sst),))
            c._trace_ring=vals
            if present:
                del c.branch_credit_bool_enabled
        return sha(m)
    finally:
        for c,(ring,flag,present) in zip(m.columns,saved):
            c._trace_ring=ring
            if present:
                c.branch_credit_bool_enabled=flag


def test_native_compact_bool_exact_forward_historical_and_same_tick_update():
    base,compact=owner(),owner()
    for c in compact.columns:
        c.branch_credit_bool_enabled=True
    for m in (base,compact):
        for c in m.columns:
            c.dendrite.plateau.fill_(3.)
            c.v_sst.fill_(1.)
    for t in (1,2):
        a,b=step(base,t),step(compact,t)
        assert torch.equal(a.zone_event_frames[0].mesh_activity,
                           b.zone_event_frames[0].mesh_activity)
        assert data_sha256(a.zone_event_frames[0].spikes_by_zone)==data_sha256(b.zone_event_frames[0].spikes_by_zone)
        assert sha(base)==project_to_v1(compact)
        for i,c in enumerate(compact.columns):
            old=receipt(base.columns[i],t)[8]
            new=receipt(c,t)[8]
            assert new[:2]==("branch-credit-v2-bool",t)
            assert new[3].dtype==torch.bool and old[3].dtype==torch.float32
            assert torch.equal(new[3].float(),old[3])
            assert torch.equal(new[3].float(),c.dendrite._last_on)
            assert new[3].element_size()*4==old[3].element_size()
            assert new[3].data_ptr()!=c.dendrite._last_on.data_ptr()
    assert sha(base)!=sha(compact)
    for t in (1,2):
        for a,b in zip(base.columns,compact.columns):
            err=torch.full((32,),.5)
            eff_a=a.inject_apical_error(err,tick_id=t)
            eff_b=b.inject_apical_error(err,tick_id=t)
            a.learn_apical_gate_for_tick(eff_a,tick_id=t)
            b.learn_apical_gate_for_tick(eff_b,tick_id=t)
            assert torch.equal(eff_a,eff_b)
        assert sha(base)==project_to_v1(compact)


@pytest.mark.parametrize("dynamic",[False,True])
def test_mixed_receipts_full_strict_and_dynamic_restore(dynamic):
    m=owner()
    step(m,1)
    for c in m.columns:c.branch_credit_bool_enabled=True
    step(m,2)
    assert receipt(m.columns[0],1)[8][0]=="branch-credit-v1"
    assert receipt(m.columns[0],2)[8][0]=="branch-credit-v2-bool"
    before=sha(m)
    ring_hash=data_sha256(m.columns[0]._trace_ring)
    snap=m.export_dynamic_state_dict() if dynamic else m.export_state_dict()
    step(m,3);step(m,4)
    if dynamic:
        m.load_dynamic_state_dict(snap)
        assert data_sha256(m.export_dynamic_state_dict())==data_sha256(snap)
    else:
        m.load_state_dict(snap,remove_missing_attributes=True)
        assert sha(m)==before
    assert data_sha256(m.columns[0]._trace_ring)==ring_hash
    assert receipt(m.columns[0],2)[8][3].dtype==torch.bool
    assert receipt(m.columns[0],1)[8][3].dtype==torch.float32


@pytest.mark.parametrize("compact", [False,True])
def test_malformed_plateau_value_or_dtype_rejected_before_learning(compact):
    m=owner()
    for c in m.columns:c.branch_credit_bool_enabled=compact
    step(m,1);step(m,2)
    c=m.columns[0]
    slot=c._trace_ring_tick_id.index(1)
    trace=c._trace_ring[slot];ev=list(trace[8])
    ev[3]=torch.full(ev[3].shape,.5,dtype=torch.float32)
    c._trace_ring[slot]=trace[:8]+(tuple(ev),)
    before=sha(m)
    with pytest.raises(ValueError,match="historical dendritic receipt"):
        c.inject_apical_error(torch.ones(32),tick_id=1)
    assert sha(m)==before
