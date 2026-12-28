"""Detached codec bit/geometry and actual private export/load seam tests."""
from dataclasses import replace
import hashlib
from types import SimpleNamespace
import pytest
import torch

from tools.probes.private_snapshot_codec import (
    CODECS, MAX_RAW, codec_available, encode, decode, shape_nbytes,
)
from tools.probes.native_snapshot_codec_tournament import ARMS, private_codec_scope
from ziwago.cortex import moe_cortex as mc


def fixture():
    # Test all float bit patterns as bytes, including -0, +/-Inf, and NaN
    # payloads. No fp arithmetic or numeric equality in the witness.
    x = torch.arange(512*512, dtype=torch.int32).reshape(512,512)
    x[0,:6] = torch.tensor([0, -2147483648, 0x7FC01234, 0x7F800000,
                             -8388608, 0x7FA12345], dtype=torch.int32)
    return x.view(torch.float32)


@pytest.mark.parametrize("codec", CODECS)
def test_exact_bit_round_trip_and_reject_malformed(codec):
    if not codec_available(codec):
        pytest.skip("optional codec absent")
    tensor = fixture()
    raw = memoryview(tensor.numpy()).cast("B")
    packet = encode(codec, tensor.numpy())
    restored = decode(packet, raw.nbytes)
    assert memoryview(restored) == raw
    for bad_size in (True, 0, raw.nbytes-4, raw.nbytes+4, MAX_RAW+4):
        with pytest.raises(ValueError):
            decode(packet, bad_size)
    # First reject tampering using stored hash, then independently reject
    # wrong lengths/trailing data with an updated hash (private packet only).
    for payload in (packet.payload[:-1], packet.payload + b"extra"):
        with pytest.raises(ValueError):
            decode(replace(packet, payload=payload), raw.nbytes)
        with pytest.raises(ValueError):
            decode(replace(packet, payload=payload,
                           stored_sha256=hashlib.sha256(payload).digest()), raw.nbytes)
    with pytest.raises(ValueError):
        decode(replace(packet, raw_sha256=bytes(32)), raw.nbytes)
    with pytest.raises(ValueError):
        decode(replace(packet, logical_nbytes=raw.nbytes+4), raw.nbytes)


@pytest.mark.parametrize("arm",[a for a in ARMS if a != "raw"])
def test_actual_export_load_shared_snapshot_and_no_global_leak(arm):
    if arm != "stock" and not codec_available(arm):
        pytest.skip("optional codec absent")
    bank = fixture()
    before = bank.view(torch.int32).clone()
    root = SimpleNamespace(u_syn=bank, eligibility=bank)
    codec0, klass0 = mc.zlib, mc._PackedSynapse
    with private_codec_scope(arm) as stats:
        state = mc.export_runtime_paths(root, [("u_syn",),("eligibility",)],
                                        pack_synapses=True)
        assert state["runtime_version"] == 1
        assert state["values"][0] is state["values"][1]
        assert stats["pack_calls"] == 1
        bank.zero_()
        mc.load_runtime_paths(root, state, reuse_current_tensors=True)
        assert root.u_syn is root.eligibility is bank
        assert torch.equal(bank.view(torch.int32), before)
        assert stats["unpack_calls"] == 1
        # Public non-private export remains ordinary tensor.
        public = mc.export_runtime_paths(root, [("u_syn",)], pack_synapses=False)
        assert type(public["values"][0]) is torch.Tensor
    assert mc.zlib is codec0 and mc._PackedSynapse is klass0
    with pytest.raises(RuntimeError, match="deliberate"):
        with private_codec_scope(arm):
            raise RuntimeError("deliberate")
    assert mc.zlib is codec0 and mc._PackedSynapse is klass0


@pytest.mark.parametrize("shape", [(), (0,), (-1,), (True,), (1.,), (MAX_RAW,), [4]])
def test_shape_bound(shape):
    with pytest.raises(ValueError):
        shape_nbytes(shape)


def _summary_fixture(arm, warm_eval, warm_receipt, peak=100, result_sha="r"):
    start=dict(arm=arm, seed=71, geometry=[4,512], assets={}, vocabulary_count=5,
               vocabulary_sha256="v", projected_initial_sha="a", panel=["first","second"],
               source_files={"probe":"p"}, cutoff=1048576,
               source={"runtime_source_sha256":"s"})
    rows=[]
    for i,phase in enumerate(("cold","warm")):
        rows.append(dict(index=i,case_key=start["panel"][i],cache_phase=phase,
                         result_sha=result_sha,projected_post_sha="s",native_ticks=2,
                         eventful_positions=1,observed_positions=1,
                         eval_s=warm_eval,eval_plus_receipt_s=warm_receipt,
                         codec=dict(pack_s=0,unpack_s=0,payload_bytes=1,raw_bytes=1),
                         absolute_peak_rss_bytes=peak,rss_sample_peak_bytes=peak,
                         raw_budget=None))
    return dict(start=start,trials=rows,sha256="h")


def test_summary_gate_uses_faster_stock_pair_and_memory():
    from tools.probes.summarize_snapshot_codec_tournament import summarize
    a=_summary_fixture("stock",1.,2.)
    b=_summary_fixture("stock",.95,1.9)
    # 14% against first stock is not a robust 10% against the faster bracket.
    c=_summary_fixture("zstd",.86,1.6)
    row=summarize(c,a,b)
    assert row["small_panel_memory_gate"] and not row["small_panel_timing_gate"]
    c=_summary_fixture("zstd",.84,1.6,peak=101)
    assert not summarize(c,a,b)["small_panel_timing_gate"]
    c=_summary_fixture("zstd",.84,1.6)
    row=summarize(c,a,b)
    assert row["small_panel_workflow_gate"] and not row["admitted"]


def test_summary_never_treats_native_mismatch_as_speedup():
    from tools.probes.summarize_snapshot_codec_tournament import summarize
    a=_summary_fixture("stock",1.,2.)
    b=_summary_fixture("stock",.95,1.9)
    c=_summary_fixture("zstd",.1,.2,result_sha="other")
    row=summarize(c,a,b)
    assert row["parity_vs_first_stock"]==0 and not row["small_panel_timing_gate"]
    c["start"]["vocabulary_count"]=6
    with pytest.raises(ValueError):
        summarize(c,a,b)
