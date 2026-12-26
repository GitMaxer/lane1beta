"""CPU native tiny fixture with real BPE memoization and exact state hash."""
import copy
import pytest
import torch
from test_trace_first_trainer import tiny, _encode
from ziwago.app import tokenizer
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.native_replay_capture import NativeReplayCase,capture_native_replay_cases
from ziwago.organism.trace_anchor import save_trace_anchor

@pytest.mark.parametrize("capture_zones,strict",[(False,False),(True,False),(True,True)])
def test_new_bpe_piece_does_not_change_capture_source(tiny,monkeypatch,tmp_path,capture_zones,strict):
    # The fixture vocabulary produces the same ids as the normal stand-in
    # fixture while exercising actual Flat.encode_text and shared BPE cache.
    vocab={" "+w:_encode(w)[0] for w in ["What","neurons","integrate","sensory","signals"]}
    monkeypatch.setattr(tokenizer,"_WORKER_VOCAB",vocab)
    monkeypatch.setattr(tokenizer,"_WORKER_MERGES",{})
    monkeypatch.setattr(tokenizer,"_WORKER_CACHE",{})
    del tiny.encode_text
    cfg=copy.deepcopy(tiny.life.cfg)
    cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    # Mirror Wave16: earlier cases warmed before anchor, additional protected
    # responses only observed under evaluation_context, which rolls cache back.
    tiny.encode_text("What neurons");tiny.encode_text("neurons integrate")
    with tiny.evaluation_context():
        assert tiny.encode_text("sensory signals")==_encode("sensory signals")
    assert " sensory" not in tokenizer._WORKER_CACHE
    path=tmp_path/"anchor.pt"
    receipt=save_trace_anchor(tiny,path)
    source=export_native_bundle(tiny)["export_sha256"]
    before=tiny.export_runtime_state()
    case=NativeReplayCase("protected","B","What sensory","sensory signals",("sensory signals",))
    try:
        cap,res=capture_native_replay_cases(tiny,[case],anchor_path=path,anchor_receipt=receipt,
            max_positions=3,max_seconds=60.,max_physical_ticks=100,disposable=True,capture_zones=capture_zones,
            verify_destination_support=strict)
    except RuntimeError as err:
        after=tiny.export_runtime_state()
        diff=[k for k in before if data_sha256(before[k])!=data_sha256(after[k])]
        print("DIFF",diff,"cache_keys_after",sorted(tokenizer._WORKER_CACHE),"ERROR",str(err))
        raise
    assert res["source_restored"] and res["positions"]==3
    assert export_native_bundle(tiny)["export_sha256"]==source
    assert data_sha256(tiny.export_runtime_state())==data_sha256(before)
    assert " sensory" not in tokenizer._WORKER_CACHE
    assert " signals" not in tokenizer._WORKER_CACHE

def test_invalid_alternative_rolls_back_bpe_preflight(tiny,monkeypatch,tmp_path):
    vocab={" "+w:_encode(w)[0] for w in ["What","neurons","integrate","sensory","signals"]}
    monkeypatch.setattr(tokenizer,"_WORKER_VOCAB",vocab)
    monkeypatch.setattr(tokenizer,"_WORKER_MERGES",{})
    monkeypatch.setattr(tokenizer,"_WORKER_CACHE",{})
    del tiny.encode_text
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    tiny.encode_text("neurons integrate")
    p=tmp_path/"anchor.pt";r=save_trace_anchor(tiny,p)
    before=export_native_bundle(tiny)["export_sha256"]
    wrong=NativeReplayCase("wrong","B","What sensory","sensory signals",("neurons integrate",))
    with pytest.raises(ValueError,match="Canonical response"):
        capture_native_replay_cases(tiny,[wrong],anchor_path=p,anchor_receipt=r,
             max_positions=3,max_seconds=60.,max_physical_ticks=100,disposable=True,capture_zones=True)
    assert export_native_bundle(tiny)["export_sha256"]==before
    assert " sensory" not in tokenizer._WORKER_CACHE

def test_two_cases_repeated_zonal_capture_exact(tiny,monkeypatch,tmp_path):
    vocab={" "+w:_encode(w)[0] for w in ["What","neurons","integrate","sensory","signals"]}
    monkeypatch.setattr(tokenizer,"_WORKER_VOCAB",vocab)
    monkeypatch.setattr(tokenizer,"_WORKER_MERGES",{})
    monkeypatch.setattr(tokenizer,"_WORKER_CACHE",{})
    del tiny.encode_text
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    tiny.encode_text("neurons integrate")
    p=tmp_path/"anchor.pt";r=save_trace_anchor(tiny,p)
    before=export_native_bundle(tiny)["export_sha256"]
    cases=[NativeReplayCase("a","A","What neurons","neurons integrate",("neurons integrate",)),
           NativeReplayCase("b","B","What sensory","sensory signals",("sensory signals",))]
    captures=[]
    for _ in range(2):
        cap,res=capture_native_replay_cases(tiny,cases,anchor_path=p,anchor_receipt=r,max_positions=6,
                   max_seconds=60.,max_physical_ticks=100,disposable=True,capture_zones=True,verify_destination_support=True)
        assert res["source_restored"] and res["positions"]==6
        assert export_native_bundle(tiny)["export_sha256"]==before
        assert " sensory" not in tokenizer._WORKER_CACHE
        assert "_event_code" not in vars(tiny.spiking_language_loop)
        assert "cortical_features" not in vars(tiny.spiking_language_loop)
        captures.append(res["batch_sha256"])
    assert captures[0]==captures[1]

def test_no_tick_snapshot_fingerprint_and_observer_attach_readonly(tiny,tmp_path):
    from ziwago.cognition.language.trace_capture import capture_native_observations
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    before=export_native_bundle(tiny)["export_sha256"]
    full_before=data_sha256(tiny.export_runtime_state())
    assert data_sha256(tiny.export_runtime_state())==full_before
    with tiny.evaluation_context():
        pass
    assert export_native_bundle(tiny)["export_sha256"]==before
    with pytest.raises(RuntimeError,match="Incomplete, unpaired"):
        with capture_native_observations(tiny.spiking_language_loop,capture_zones=True,verify_destination_support=True):
            pass
    assert export_native_bundle(tiny)["export_sha256"]==before
    assert "_event_code" not in vars(tiny.spiking_language_loop)
    assert "cortical_features" not in vars(tiny.spiking_language_loop)

def test_physical_observer_exception_rolls_back(tiny,monkeypatch,tmp_path):
    vocab={" "+w:_encode(w)[0] for w in ["What","neurons","integrate","sensory","signals"]}
    monkeypatch.setattr(tokenizer,"_WORKER_VOCAB",vocab)
    monkeypatch.setattr(tokenizer,"_WORKER_MERGES",{})
    monkeypatch.setattr(tokenizer,"_WORKER_CACHE",{})
    del tiny.encode_text
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    tiny.encode_text("neurons integrate")
    p=tmp_path/"anchor.pt";r=save_trace_anchor(tiny,p)
    before=export_native_bundle(tiny)["export_sha256"]
    with pytest.raises(ValueError,match="Physical zone capture budget exceeded"):
        capture_native_replay_cases(tiny,[NativeReplayCase("p","B","What sensory","sensory signals",("sensory signals",))],
           anchor_path=p,anchor_receipt=r,max_positions=3,max_seconds=60.,max_physical_ticks=100,disposable=True,
           capture_zones=True,verify_destination_support=True,max_zone_cells=1)
    assert export_native_bundle(tiny)["export_sha256"]==before
    assert " sensory" not in tokenizer._WORKER_CACHE
    assert "_event_code" not in vars(tiny.spiking_language_loop)
    assert "cortical_features" not in vars(tiny.spiking_language_loop)
