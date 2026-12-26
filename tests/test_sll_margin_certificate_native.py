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


def test_minimal_native_bridge_preserves_source_and_native_dtype(tiny,tmp_path):
    from tools.probes.sll_minimal_intervention import solve_native_capture_minimal
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    path=tmp_path/'intervention-anchor.pt';anchor=save_trace_anchor(tiny,path)
    before=export_native_bundle(tiny)['export_sha256']
    state=data_sha256(tiny.export_runtime_state())
    tick=int(tiny.chemistry.tick)
    c=NativeReplayCase('a','scene','Which neuron','neurons',('neurons',))
    batch,receipt=capture_native_replay_cases(tiny,[c],anchor_path=path,anchor_receipt=anchor,
        disposable=True,max_positions=3,max_seconds=60.)
    kw=dict(anchor_path=path,anchor_receipt=anchor,radius=.25,sweeps=8,outer_steps=2)
    request=[('a:0',tiny.eos_token_id,.1)]
    result=solve_native_capture_minimal(tiny,batch,receipt,request,**kw)
    assert result['requested_constraints']==result['scored_constraints']+len(result['eventless_constraints'])==1
    assert result['source_restored'] and result['native_ticks']==0 and not result['release_permitted']
    if result['intervention'] is not None:
        patch=result['intervention']['candidate']
        if patch is not None:
            assert result['intervention']['verification']['verified']
            assert patch['dtype']==str(tiny.spiking_language_loop.w_projector.detach().cpu().numpy().dtype)
            assert patch['native_token_ids']==[tiny.spiking_language_loop.token_ids[i] for i in patch['native_column_indices']]
    with pytest.raises(ValueError,match='Unknown native position'):
        solve_native_capture_minimal(tiny,batch,receipt,[('missing:0',tiny.eos_token_id,.1)],**kw)
    assert int(tiny.chemistry.tick)==tick
    assert export_native_bundle(tiny)['export_sha256']==before
    assert data_sha256(tiny.export_runtime_state())==state


def test_full_vocab_native_bridge_exact_anchor(tiny,tmp_path):
    from tools.probes.sll_active_vocabulary import solve_native_full_vocabulary
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    path=tmp_path/'full-vocab-anchor.pt';anchor=save_trace_anchor(tiny,path)
    before=export_native_bundle(tiny)['export_sha256']
    state=data_sha256(tiny.export_runtime_state());tick=int(tiny.chemistry.tick)
    c=NativeReplayCase('a','scene','Which neuron','neurons',('neurons',))
    batch,receipt=capture_native_replay_cases(tiny,[c],anchor_path=path,anchor_receipt=anchor,
        disposable=True,max_positions=3,max_seconds=60.)
    kw=dict(anchor_path=path,anchor_receipt=anchor,radius=.25,chunk=8,max_rounds=2,max_constraints=8,sweeps=8,outer_steps=2)
    result=solve_native_full_vocabulary(tiny,batch,receipt,[('a:0',.1)],**kw)
    assert result['requested_constraints']==result['scored_constraints']+len(result['eventless_constraints'])==1
    assert result['source_restored'] and result['native_ticks']==0 and not result['release_permitted']
    if result['full_vocabulary_intervention'] is not None:
        report=result['full_vocabulary_intervention']
        assert report['vocabulary_columns']==len(tiny.spiking_language_loop.token_ids)
        if report['candidate'] is not None:
            assert report['final_audit']['verified'] and report['full_registered_vocabulary_verified']
            patch=report['candidate']
            assert patch['native_token_ids']==[tiny.spiking_language_loop.token_ids[i] for i in patch['native_column_indices']]
    with pytest.raises(ValueError,match='Unknown native position'):
        solve_native_full_vocabulary(tiny,batch,receipt,[('missing:0',.1)],**kw)
    assert int(tiny.chemistry.tick)==tick
    assert export_native_bundle(tiny)['export_sha256']==before
    assert data_sha256(tiny.export_runtime_state())==state
