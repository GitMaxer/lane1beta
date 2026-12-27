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
from nightlab_native_fixtures import fixture, controlled_inputs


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
