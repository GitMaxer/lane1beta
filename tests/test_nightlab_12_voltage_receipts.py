"""Actual cold capture regression and offline receipt boundaries."""
import json
import struct
import zlib

import pytest
import torch

from ziwago.core.synapse import GenesisSynapse, _W_EFF_CACHE
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.nightlab_round12_voltage import capture,pack,unpack,schedule,MAGIC
from test_scco_integration import reduced


@pytest.mark.parametrize('voltage,contacts',[(True,False),(False,True),(True,True)])
@pytest.mark.parametrize('globally_closed',[False,True])
def test_cold_silent_native_moe_capture(contacts,voltage,globally_closed):
    m=SparselyGatedCorticalMoE(3,32,64,seed=314)
    if contacts:m.capture_cell_contacts=True
    if voltage:m._query_integration={}
    for c in m.columns:
        if globally_closed:
            c.w_ff.collect_telemetry=True
            c.pyr.v_a.fill_(c.pyr.cfg.e_l-10.)
        assert c.w_ff not in _W_EFF_CACHE
    x=torch.ones(64) if globally_closed else torch.zeros(64)
    f=m.step(x,route_lock_ids=[0,1],learn=False,organism_context=dict(
        tick=1,zone_atp=torch.ones(3),zone_ado=torch.zeros(3),p_release=1.,
        da_phasic=0.,is_sleep_tick=False,learning_enabled=False)).zone_event_frames[0]
    assert set(f.active_zone_ids)=={0,1}
    for zone in f.active_zone_ids:
        c=m.columns[zone]
        # No effective projection buffer was materialized by the silent path.
        assert c.w_ff not in _W_EFF_CACHE
        if contacts:
            ids,rows=f.cell_contacts[zone]
            assert ids.numel()==0 and rows.shape==(0,64)
        if voltage:
            ids,now,past,rot=f.voltage_rows[zone]
            assert torch.equal(ids,(f.spikes_by_zone[zone,0]>0).nonzero().flatten())
            assert torch.count_nonzero(m._query_integration[zone]['d'])==0
            assert torch.count_nonzero(now)==0


def test_missing_buffer_for_nonzero_projection_remains_integrity_error(monkeypatch):
    core=reduced(seed=314,zones=3,width=32)
    core.moe_cortex.capture_cell_contacts=True
    for col in core.moe_cortex.columns:
        col.w_ff.mask.fill_(True);col.w_ff.w_slow.fill_(.25)
        col.w_ff.w_fast.zero_();col.w_ff.u_syn.fill_(1)
    def missing(self):raise RuntimeError('Missing drive-time weight buffer')
    monkeypatch.setattr(GenesisSynapse,'borrow_drive_weight',missing)
    with pytest.raises(RuntimeError,match='Missing drive-time weight buffer'):
        core.life.tick(core,torch.ones(64),route_lock_ids=[0,1])


def test_actual_native_complete_schedule_roundtrip_and_observer_parity():
    captured=schedule(True);controls=schedule(False)
    assert len(captured)==len(controls)==8
    for a,b in zip(captured,controls):
        assert all(a[k]==b[k] for k in ('tick','physical_frame','physical_state'))
        assert set(a['meta']['active']).isdisjoint(a['meta']['unobserved'])
        assert set(a['meta']['active']+a['meta']['unobserved'])=={0,1,2}
    assert any(x['input_nonzero']==0 and x['sample_now_nonzero']==0 and x['sample_past_nonzero']>0 for x in captured)
    assert any(all(v==0 for v in x['meta']['spike_row_counts'].values()) for x in captured)
    assert any(any(v>0 for v in x['meta']['spike_row_counts'].values()) for x in captured)
    assert any(any(v==0 for v in x['meta']['spike_row_counts'].values()) and
               any(v>0 for v in x['meta']['spike_row_counts'].values()) for x in captured)


def test_late_capture_rejects_stale_frame():
    c=reduced(seed=314,zones=3,width=32);c.moe_cortex._query_integration={}
    f=c.life.tick(c,torch.zeros(64),route_lock_ids=[0,1]).zone_event_frames[0]
    c.life.tick(c,torch.ones(64),route_lock_ids=[1,2])
    with pytest.raises(ValueError,match='current physical tick'):capture(c,f)


def test_codec_exact_signed_zero_nan_payload_empty_and_noncontiguous():
    bits=torch.tensor([0,-2147483648,2143289345,2143289346],dtype=torch.int32)
    values={'bits':bits.view(torch.float32),'empty':torch.empty(0,2,64),
            'strided':torch.arange(30,dtype=torch.float64).reshape(5,6).t(),
            'bool':torch.tensor([True,False]),'scalar':torch.tensor(7,dtype=torch.int64)}
    meta={'active':[1],'unobserved':[0],'tick':9}
    blob,_,_=pack(meta,values)
    m,t=unpack(blob)
    assert data_sha256({'meta':meta,'tensors':values})==data_sha256({'meta':m,'tensors':t})
    assert torch.equal(t['bits'].view(torch.int32),bits)


def test_codec_rejects_corrupted_payload_and_shape():
    blob,_,_=pack({'tick':1},{'x':torch.ones(2)})
    with pytest.raises((ValueError,zlib.error)):unpack(blob[:-1])
    start=len(MAGIC)+4;n=struct.unpack_from('>I',blob,len(MAGIC))[0]
    header=json.loads(blob[start:start+n])
    header['fields'][0]['shape']=[4]
    new=json.dumps(header).encode()
    corrupt=MAGIC+struct.pack('>I',len(new))+new+blob[start+n:]
    with pytest.raises(ValueError,match='field size'):unpack(corrupt)


def test_exact_prior_capture_cold_failure_and_ordinary_raw_parity():
    from tools.probes.nightlab_round12_voltage import exact_prior_capture
    with exact_prior_capture():
        with pytest.raises(RuntimeError,match='Missing drive-time weight buffer'):
            schedule(True)
        prior=schedule(True,silent=False)
    after=schedule(True,silent=False)
    for a,b in zip(prior,after):
        assert all(a[k]==b[k] for k in ('full_observer_state','full_observer_frame','exact_receipt_sha'))
