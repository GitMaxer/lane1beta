"""Lossless feature block exact bit patterns and actual native owner parity."""
import pytest
import torch

from ziwago.research.cam_replay_codec import encode_event_bank,decode_event_bank,pack_native_replay_bank
from ziwago.research.cam_projector_replay import ReplayPolicy,apply_projector_replay
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity


def test_feature_block_exact_bits_and_corruption():
    g=torch.Generator().manual_seed(5)
    x=torch.randn(8,128,generator=g)
    x[:,0]=-0.;x[:,1]=torch.finfo(torch.float32).tiny
    rows=[dict(feature=v.clone(),target=i%3,source="native-test",tick_ids=[i]) for i,v in enumerate(x)]
    sha=data_sha256(rows);e,r=encode_event_bank(rows,expected_sha256=sha)
    got=decode_event_bank(e,expected_sha256=sha)
    assert data_sha256(got)==sha
    assert torch.equal(torch.stack([v["feature"] for v in got]).view(torch.int32),x.view(torch.int32))
    assert r["feature_bytes"]==x.numel()*4
    with pytest.raises(ValueError):decode_event_bank(e,expected_sha256="0"*64)
    with pytest.raises(ValueError):decode_event_bank({**e,"frame":e["frame"][:-1]},expected_sha256=sha)
    with pytest.raises(ValueError):encode_event_bank(rows,expected_sha256="0"*64)


def test_native_owner_packing_replay_copies_identical():
    from tools.probes.cam_native_phase37 import capture_wave
    from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES
    c,old,*_=_build_forks(17)
    source=runtime_source_sha256();initial=c.export_runtime_state();sha=data_sha256(initial)
    make,idx=curriculum(c,old[:2],1,"cam_replay_block_unit")
    pilot,plan=_wave(c,make,idx,1,sha,source,policy=POLICIES["native"],contrast=0.,pilot=True)
    c.load_runtime_state(initial,remove_missing_attributes=True)
    observed=capture_wave(c,make,idx,sha,source,plan);_same_exposure(pilot,observed)
    bank_sha=observed["capture"]["bank_sha256"]
    dense=c.export_runtime_state();anchor=_identity(c);tick=int(c.chemistry.tick)
    kw=dict(policy=ReplayPolicy("error",budget=2),expected_bank_sha256=bank_sha,source_sha256=source,disposable=True)
    ordinary=apply_projector_replay(c,anchor_sha256=anchor,**kw)
    c.load_runtime_state(dense,remove_missing_attributes=True)
    pack=pack_native_replay_bank(c,expected_sha256=bank_sha,anchor_sha256=anchor,source_sha256=source,disposable=True)
    assert pack["released_feature_tensors"]==pack["records"] and pack["packed_accounted_bytes"]<pack["dense_accounted_bytes"]
    packed=c.export_runtime_state();packed_anchor=_identity(c)
    c.load_runtime_state(packed,remove_missing_attributes=True)
    assert _identity(c)==packed_anchor
    compressed=apply_projector_replay(c,anchor_sha256=packed_anchor,**kw)
    assert ordinary==compressed
    assert int(c.chemistry.tick)==tick
