"""Logical typed digest respects lazy native tensor value bits."""
import json
import pytest
import torch

from ziwago.organism import trainer_handoff as th
from ziwago.organism import native_slot_bundle as nb
from tools.probes.nightlab_round05_native_response import fixture
from test_trainer_handoff import make_plan


def raw(t):
    # Independent materialization of logical values, then dtype bitcast.
    return t.detach().clone().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def sample(kind,layout):
    base=torch.arange(120,dtype=torch.float32).reshape(10,12)
    # Exact signed zeros and NaN payload bits, not numeric equality.
    base.view(torch.int32)[0,:4]=torch.tensor([0,-2147483648,0x7FC01234,0x7F800000],dtype=torch.int32)
    if kind=="real_neg":
        t=torch._neg_view(base)
    elif kind in {"fp16_neg","bf16_neg","fp64_neg"}:
        dtype={"fp16_neg":torch.float16,"bf16_neg":torch.bfloat16,"fp64_neg":torch.float64}[kind]
        t=torch._neg_view(base.to(dtype))
    elif kind=="int16_neg":
        t=torch._neg_view(torch.arange(-60,60,dtype=torch.int16).reshape(10,12))
    elif kind=="complex_conj":
        imag=base.clone();imag.view(torch.int32)[1,:3]=torch.tensor([-2147483648,0x7FC43210,0],dtype=torch.int32)
        t=torch.complex(base,imag).conj()
    elif kind=="complex_both":
        t=torch._neg_view(torch.complex(base,base.clone()).conj())
    else:
        raise AssertionError(kind)
    if layout=="strided":
        t=t.T
    elif layout=="expanded":
        t=t[0:1].expand(20,-1)
    elif layout=="scalar":
        t=t[0,1]
    return t


@pytest.mark.parametrize("kind",["real_neg","fp16_neg","fp64_neg","int16_neg","complex_conj"])
@pytest.mark.parametrize("layout",["contiguous","strided","expanded","scalar"])
def test_lazy_logical_chunks_exact_raw_identity(monkeypatch, kind, layout):
    t=sample(kind,layout)
    assert t.is_neg() or t.is_conj()
    independent=t.detach().clone()
    pointer=t.data_ptr();version=t._version;flags=(t.is_neg(),t.is_conj())
    for limit in (32,64,1024*1024):
        monkeypatch.setattr(th,"_CHUNK",limit)
        chunks=list(th._tensor_chunks(t))
        assert all(len(c)<=max(limit,t.element_size()) for c in chunks)
        assert b"".join(bytes(c) for c in chunks)==raw(independent)
        assert th.data_sha256(t)==th.data_sha256(independent)
        # Repeated references and all framing are retained.
        assert th.data_sha256({"same":[t,t]})==th.data_sha256({"same":[independent,independent]})
    assert t.data_ptr()==pointer and t._version==version and (t.is_neg(),t.is_conj())==flags


@pytest.mark.parametrize("both",[False,True])
def test_complex_negative_flag_without_canonical_materialization_fails_closed(monkeypatch,both):
    # PyTorch 2.6 CPU complex neg can materialize differently depending on
    # shape/chunk: full strided clone and independent row clone have opposite
    # signed zero bits. Do not hash one as if it were the other.
    base=torch.zeros((10,12),dtype=torch.complex64)
    t=torch._neg_view(base.T.conj() if both else base.T)
    saved=raw(t)
    sliced=b"".join(raw(row) for row in t)
    # This documents the independently observed runtime ambiguity; on a future
    # PyTorch release it may disappear. Digest contract stays conservative
    # until that version/layout is qualified.
    assert len(saved)==len(sliced)==t.numel()*t.element_size()
    for chunk in (32,64,1024*1024):
        monkeypatch.setattr(th,"_CHUNK",chunk)
        with pytest.raises(th.HandoffError,match="complex negative"):
            th.data_sha256(t)
    materialized=t.clone()
    assert not materialized.is_neg() and not materialized.is_conj()
    assert th.data_sha256(materialized)==th.data_sha256(materialized.contiguous())


def test_bf16_negative_flag_with_noncanonical_nan_materialization_fails_closed(monkeypatch):
    t=sample("bf16_neg","contiguous")
    for chunk in (32,64,1024*1024):
        monkeypatch.setattr(th,"_CHUNK",chunk)
        with pytest.raises(th.HandoffError,match="BF16 negative"):
            th.data_sha256(t)
    materialized=t.clone()
    assert not materialized.is_neg()
    assert th.data_sha256(materialized)==th.data_sha256(materialized.contiguous())


def test_lazy_sign_zero_is_not_erased():
    a=torch.tensor([0.],dtype=torch.float32)
    assert th.data_sha256(torch._neg_view(a))!=th.data_sha256(a)
    assert raw(torch._neg_view(a))==raw(torch.tensor([-0.]))


@pytest.mark.parametrize("entry",["bundle","slot"])
def test_live_owner_same_logical_projector_export_is_readonly(entry):
    core=fixture(19,capacitance=.1,ff_strength=2.,dwell=3)
    try:
        loop=core.spiking_language_loop
        before=th.data_sha256(core.export_runtime_state())
        plan=make_plan()
        plan["zone_corridors"].append(dict(plan["zone_corridors"][-1],zone=2))
        export=nb.export_native_bundle if entry=="bundle" else lambda c:th.export_module(c,"decoder_sll",plan)
        ordinary=export(core)
        w=loop.w_projector
        # Same logical weights, distinct nonoverlapping valid projector backing.
        # This is not a new layout or changed model value.
        lazy=torch._neg_view(-w)
        assert lazy.is_neg() and raw(lazy)==raw(w)
        loop.w_projector=lazy
        assert th.data_sha256(core.export_runtime_state())==before
        ptr=lazy.data_ptr();version=lazy._version;tick=core.chemistry.tick
        got=export(core)
        assert th.data_sha256(got)==th.data_sha256(ordinary)
        if entry=="bundle":
            candidate=nb.make_native_bundle(ordinary,ordinary["weights"],
                learning_rule_id="fixture",live_refinement_mode="chemistry_gain_only")
            nb._validate(core,ordinary,candidate)
        else:
            candidate=th.make_candidate(ordinary,ordinary["base_weights"],
                learning_rule_id="fixture",live_refinement_mode="chemistry_gain_only",
                pretrain_seconds=1.,training_case_ids=["fit-0"])
            th.verify_original(core,ordinary,candidate)
        assert lazy._version==version and lazy.data_ptr()==ptr and core.chemistry.tick==tick
        # Exact byte mismatch remains rejected. A single value is flipped,
        # with no dtype, shape or storage changes.
        with torch.no_grad():
            lazy[0,0].neg_()
        assert raw(lazy)!=raw(w)
        with pytest.raises(th.HandoffError,match="exact paused original"):
            if entry=="bundle":
                nb._validate(core,ordinary,candidate)
            else:
                th.verify_original(core,ordinary,candidate)
        with torch.no_grad():
            lazy[0,0].neg_()
        assert th.data_sha256(core.export_runtime_state())==before
        assert lazy._version==version+2
        version=lazy._version
        assert loop.w_projector is lazy and lazy.is_neg()
        assert lazy.data_ptr()==ptr and lazy._version==version and core.chemistry.tick==tick
    finally:
        core.close()


def parity_receipt():
    core=fixture(19,capacitance=.1,ff_strength=2.,dwell=3)
    try:
        w=core.spiking_language_loop.w_projector
        before=th.data_sha256(core.export_runtime_state())
        export=nb.export_native_bundle(core)
        # Runtime-source identity legitimately changes after source patch.
        # Compare actual serialized state and independent weights/constraints.
        normalized={k:v for k,v in export.items() if k!="export_sha256"}
        normalized["original"]={k:v for k,v in export["original"].items() if k!="runtime_source_sha256"}
        result=dict(runtime_sha=before,non_weight_sha=export["original"]["non_weight_state_sha256"],
            weights_sha=th.data_sha256(export["weights"]),projector_sha=th.data_sha256(w),
            normalized_export_sha=th.data_sha256(normalized),
            tick=int(core.chemistry.tick),source_sha=export["original"]["runtime_source_sha256"])
        core.spiking_language_loop.w_projector=torch._neg_view(-w)
        lazy=core.spiking_language_loop.w_projector
        result["lazy_runtime_sha"]=th.data_sha256(core.export_runtime_state())
        try:
            got=nb.export_native_bundle(core)
        except RuntimeError as err:
            result["lazy_export_error"]=str(err)
        else:
            result["lazy_export_equal"]=th.data_sha256(got)==th.data_sha256(export)
        result["lazy_owner_unchanged"]=core.spiking_language_loop.w_projector is lazy and lazy.is_neg()
        result["restored_raw_sha"]=th.data_sha256(core.export_runtime_state())
        ambiguity={}
        for both in (False,True):
            base=torch.zeros((10,12),dtype=torch.complex64)
            t=torch._neg_view(base.T.conj() if both else base.T)
            full=raw(t); sliced=b"".join(raw(row) for row in t)
            ambiguity["negative_and_conjugate" if both else "negative"]={
                "full_and_sliced_clone_same":full==sliced,
                "whole_first_complex_raw_hex":full[:8].hex(),
                "sliced_first_complex_raw_hex":sliced[:8].hex()}
        result["complex_negative_materialization_ambiguity"]=ambiguity
        bf=sample("bf16_neg","contiguous")
        whole=raw(bf)
        piece=b"".join(raw(block) for block in bf.reshape(-1).split(16))
        result["bf16_negative_materialization_ambiguity"]={
            "full_and_sliced_clone_same":whole==piece,
            "whole_first_nan_raw_hex":whole[4:6].hex(),
            "sliced_first_nan_raw_hex":piece[4:6].hex()}
        return result
    finally:
        core.close()


if __name__=="__main__":
    torch.set_num_threads(1)
    print(json.dumps(parity_receipt(),sort_keys=True))
