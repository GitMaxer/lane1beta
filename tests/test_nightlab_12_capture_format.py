"""Exact CPU physical capture receipts and independently owned buffers."""
from types import SimpleNamespace
from unittest.mock import patch
import copy
import json
import random
import numpy as np
import pytest
import torch

from test_trace_first_trainer import tiny, _encode
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.trace_frozen_replay import _payload
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.cognition.language import trace_capture as tc
from ziwago.organism import native_replay_capture as rc
from tools.probes.nightlab_round05_native_response import fixture, controlled_inputs
from tools.probes.nightlab_round12_language_capture import _destination_support_candidate


@pytest.fixture(autouse=True)
def restore_test_rng():
    state=random.getstate();np_state=np.random.get_state();torch_state=torch.random.get_rng_state()
    yield
    random.setstate(state);np.random.set_state(np_state);torch.random.set_rng_state(torch_state)


def test_complete_native_receipts_and_raw_state_exact(tiny,tmp_path,monkeypatch):
    cfg=copy.deepcopy(tiny.life.cfg)
    cfg.language_full_window=True;cfg.ticks_per_token=6
    tiny.enable_integrated_organism(cfg)
    p=tmp_path/'anchor.pt';anchor=save_trace_anchor(tiny,p)
    before=data_sha256(tiny.export_runtime_state())
    cases=[rc.NativeReplayCase('a','A','What neurons','neurons integrate',('neurons integrate',)),
           rc.NativeReplayCase('b','B','What sensory','sensory signals',('sensory signals',))]
    kw=dict(anchor_path=p,anchor_receipt=anchor,max_positions=6,max_seconds=180.,
            disposable=True,capture_zones=True,verify_destination_support=True)
    with patch.object(rc,'_zone_capture_counts',rc._zone_capture_counts_reference):
        b0,r0=rc.capture_native_replay_cases(tiny,cases,**kw)
    assert data_sha256(tiny.export_runtime_state())==before
    b1,r1=rc.capture_native_replay_cases(tiny,cases,**kw)
    assert data_sha256(tiny.export_runtime_state())==before
    assert data_sha256(_payload(b0))==data_sha256(_payload(b1))
    assert data_sha256({k:v for k,v in r0.items() if k!='capture_seconds_including_preflight'})==data_sha256({k:v for k,v in r1.items() if k!='capture_seconds_including_preflight'})
    assert sum(len(row['frames']) for row in r1['zone_capture']['evidence'])>=32
    print('R12_FULL_CAPTURE '+json.dumps({'raw_anchor':before,'raw_restored':data_sha256(tiny.export_runtime_state()),
        'receipt_sha':data_sha256({k:v for k,v in r1.items() if k!='capture_seconds_including_preflight'}),
        'batch_sha':data_sha256(_payload(b1)),'zone_sha':r1['zone_capture']['sha256'],
        'physical_ticks':r1['physical_ticks_including_prefill'],'positions':r1['positions'],
        'eventful_positions':r1['eventful_positions'],'exposure':r1['zone_capture']['exposed_ticks_by_zone'],
        'spiking':r1['zone_capture']['spiking_ticks_by_zone']},sort_keys=True))
    rows=r1['zone_capture']['evidence']
    original=data_sha256(r0['zone_capture']['evidence'])
    f0,f1=rows[0]['frames'][:2]
    for k in ('spikes','exposed','zone_afferents','router_input'):
        assert f0[k].untyped_storage().data_ptr()!=f1[k].untyped_storage().data_ptr()
        f0[k].zero_()
    assert data_sha256(r0['zone_capture']['evidence'])==original
    assert data_sha256(tiny.export_runtime_state())==before


@pytest.mark.parametrize('bad',[None,'activity','unsupported','targets','negative_weights'])
def test_structural_support_keeps_original_acceptance_and_error(bad):
    core=fixture(19,capacitance=.1,ff_strength=2.,dwell=6)
    out=core.life.present(core,controlled_inputs(1)[0],plastic_override=False,
                          hippocampal_learning_override=False,route_lock_ids=[0,1])
    loop=core.spiking_language_loop
    # Actual captured frames, altering only a local evidence copy for negatives.
    out=copy.deepcopy(out)
    mesh=core.moe_cortex.synaptic_mesh
    f=out.zone_event_frames[-1]
    if bad=='activity':
        f.mesh_activity.zero_()
    elif bad=='unsupported':
        f=next(fr for fr in out.zone_event_frames if bool((fr.mesh_final_source>=0).any()))
        winner=(f.mesh_final_source>=0).nonzero()[0]
        f.spikes_by_zone[f.mesh_final_source[tuple(winner)],0].zero_()
    elif bad=='targets':
        mesh.zone_targets[0,0,0]=-1
    elif bad=='negative_weights':
        mesh.zone_connection_weights[0,0,0]=-1
    before=data_sha256(core.export_runtime_state())
    errors=[]
    for op in (tc.validate_zonal_destination_support,_destination_support_candidate):
        try:op(loop,out);errors.append(None)
        except Exception as e:errors.append((type(e),str(e)))
    assert errors[0]==errors[1]
    if bad is not None:assert errors[0] is not None
    assert data_sha256(core.export_runtime_state())==before


@pytest.mark.parametrize('count',[0,1,65,129])
def test_zone_count_exact_and_independent(count):
    gen=torch.Generator().manual_seed(7)
    frames=tuple({'exposed':torch.rand(3,generator=gen)>.4,
                  'spikes':torch.rand(3,128,generator=gen)>.95}
                 for _ in range(count))
    evidence=[{'frames':frames[:2]},{'frames':frames[2:]}]
    before=data_sha256(evidence)
    refs=rc._zone_capture_counts_reference(evidence,3)
    actual=rc._zone_capture_counts(evidence,3)
    assert all(torch.equal(x,y) for x,y in zip(refs,actual))
    actual[0].zero_();actual[1].zero_()
    assert data_sha256(evidence)==before


def test_formatter_short_path_and_noncanonical_fallback(monkeypatch):
    frames=tuple({'exposed':torch.tensor([True,False,True]),
                  'spikes':torch.zeros(3,8,dtype=torch.bool)} for _ in range(34))
    evidence=[{'frames':frames[:17]},{'frames':frames[17:]}]
    original=rc._zone_capture_counts_packed
    seen=[]
    def track(rows,z):
        seen.append(True)
        return original(rows,z)
    monkeypatch.setattr(rc,'_zone_capture_counts_packed',track)
    rc._zone_capture_counts(evidence[:1],3)
    assert not seen
    rc._zone_capture_counts(evidence,3)
    assert seen==[True]
    frames[-1]['spikes']=torch.ones(3,16,dtype=torch.float32)
    expected=rc._zone_capture_counts_reference(evidence,3)
    actual=rc._zone_capture_counts(evidence,3)
    assert all(torch.equal(x,y) for x,y in zip(expected,actual))
    frames[-1]['spikes']=torch.ones(2,16,dtype=torch.bool)
    errors=[]
    for op in (rc._zone_capture_counts_reference,rc._zone_capture_counts):
        with pytest.raises(RuntimeError) as err:op(evidence,3)
        errors.append(str(err.value))
    assert errors[0]==errors[1]
