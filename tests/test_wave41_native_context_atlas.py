"""Actual tiny CPU Flat capture; no master, training, or G3 claim."""
import copy

from test_trace_first_trainer import tiny
from tools.probes.causal_context_atlas import ContextCase, capture_native_context_atlas
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.trace_anchor import save_trace_anchor


def test_native_context_atlas_common_reference_and_exact_rollback(tiny,tmp_path):
    cfg=copy.deepcopy(tiny.life.cfg)
    cfg.language_full_window=True
    cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    path=tmp_path/"atlas-anchor.pt"
    anchor=save_trace_anchor(tiny,path)
    before=export_native_bundle(tiny)["export_sha256"]
    out=capture_native_context_atlas(
        tiny,[ContextCase("c","f","Which noun","neurons","train")],
        anchor_path=path,anchor_receipt=anchor,disposable=True,
        routes=("episodic","tdr"),max_positions=16,max_physical_ticks=256,max_seconds=180.)
    report=out["report"]
    assert report["arm_count"]==4 and len(out["records"])==4
    assert report["source_restored"] and not report["release_permitted"]
    assert all(r["start_tick"]==anchor["anchor"]["physical_tick"] for r in out["records"])
    assert report["physical_ticks_including_prefill"]==sum(r["physical_ticks"] for r in out["records"])
    for arm,record in zip(report["overall"],out["records"]):
        assert record["rows"][-1]["target"]==tiny.eos_token_id
        for kind in ("content","eos"):
            observed=[r for r in record["rows"] if r["kind"]==kind]
            assert arm[kind]["attempts"]==len(observed)
            assert arm[kind]["eventful"]==sum(r["eventful"] for r in observed)
            if not arm[kind]["eventful"]:
                assert arm[kind]["conditional_nll"] is None
    assert all(r["status"]=="inconclusive" for r in out["neurotrust"]["routes"])
    assert export_native_bundle(tiny)["export_sha256"]==before
