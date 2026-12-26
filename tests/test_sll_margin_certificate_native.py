"""Tiny real Flat bridge; no production checkpoint or generation claim."""
import copy
import pytest
from test_trace_first_trainer import tiny
from tools.probes.sll_margin_certificate import diagnose_native_capture
from ziwago.organism.native_replay_capture import NativeReplayCase,capture_native_replay_cases
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.trainer_handoff import data_sha256


def test_native_bridge_exact_anchor_and_no_ticks(tiny,tmp_path):
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    path=tmp_path/'anchor.pt';anchor=save_trace_anchor(tiny,path)
    before=export_native_bundle(tiny)['export_sha256']
    state=data_sha256(tiny.export_runtime_state())
    tick=int(tiny.chemistry.tick)
    c=NativeReplayCase('a','scene','Which neuron','neurons',('neurons',))
    batch,receipt=capture_native_replay_cases(tiny,[c],anchor_path=path,anchor_receipt=anchor,
        disposable=True,max_positions=3,max_seconds=60.)
    assert int(batch.targets[0])!=tiny.eos_token_id
    request=[('a:0',tiny.eos_token_id,.1)]
    kw=dict(anchor_path=path,anchor_receipt=anchor,radius=.1,iterations=4)
    result=diagnose_native_capture(tiny,batch,receipt,request,**kw)
    assert result['requested_constraints']==result['scored_constraints']+len(result['eventless_constraints'])==1
    assert result['native_ticks']==0 and result['source_restored'] and not result['release_permitted']
    assert result['canonical_target_only']
    assert int(tiny.chemistry.tick)==tick
    assert export_native_bundle(tiny)['export_sha256']==before
    assert data_sha256(tiny.export_runtime_state())==state
    with pytest.raises(ValueError,match='Unknown native position'):
        diagnose_native_capture(tiny,batch,receipt,[('missing:0',tiny.eos_token_id,.1)],**kw)
    with pytest.raises(ValueError,match='identity'):
        diagnose_native_capture(tiny,batch,dict(receipt,batch_sha256='bad'),request,**kw)
    assert export_native_bundle(tiny)['export_sha256']==before
    assert data_sha256(tiny.export_runtime_state())==state
