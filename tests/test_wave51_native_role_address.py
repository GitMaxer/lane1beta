"""Wave51 natural-base small native Flat; lexical addressing, not semantic proof."""
import json
import os
from pathlib import Path

import pytest

from test_trace_first_trainer import tiny
from test_wave45_native_memory_resilience import isolate_fixture_rng
from test_wave50_native_context_learning import _reversible_fixture
from tools.probes.context_learning import run_context_learning, ROLE_ARMS
from tools.probes.memory_consolidation import panel_sha256
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.token_balance import current_training_scope
from ziwago.organism.recall_probe import current_probe
from ziwago.cognition.language.role_address import EXTRA_QUERY_PRESENTATIONS


def test_native_role_address_and_theta_factorial(tiny, tmp_path):
    corpus, keys, protected = _reversible_fixture(tiny, tmp_path)
    tiny._neuromod_reference = dict(tiny._raw_neuromod_gains())
    path = tmp_path / "wave51-anchor.pt"
    anchor = save_trace_anchor(tiny, path)
    initial = export_native_bundle(tiny)
    theta = [float(c.pyr.theta_base.mean()) for c in tiny.moe_cortex.columns]
    assert all(t != -80. for t in theta)
    result = run_context_learning(tiny, corpus, keys, protected,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(protected), anchor_path=path,
        anchor_receipt=anchor, disposable=True, max_tokens=4,
        compare_role_address=True, max_seconds=300.)
    assert export_native_bundle(tiny)["export_sha256"] == initial["export_sha256"]
    assert current_training_scope(tiny) is None and current_probe(tiny) is None
    assert result["source_restored"] and not result["release_permitted"]
    assert set(result["arms"]) == set(ROLE_ARMS)
    compact = {}
    for mode, arm in result["arms"].items():
        assert arm["modules"] == ("spiking", "hippocampus", "dendritic")
        assert arm["credit"]["content"]["planned"] == 12
        assert arm["credit"]["eos"]["planned"] == 4
        scan = mode.endswith("_theta")
        role = mode.startswith("role_address")
        for case, row in arm["recall"].items():
            r = row["role_preparation"]
            q = r["query"]
            extra = EXTRA_QUERY_PRESENTATIONS if scan else 0
            assert q["extra_query_presentations"] == extra
            assert q["mode"] == mode
            assert r["prep_hippo_ticks"] >= 2 + extra
            assert r["prep_allowed"] <= r["prep_hippo_ticks"]
            assert r["prep_direct_recall_ticks"] <= r["prep_allowed"]
            assert r["prep_consumed_windows"] <= r["prep_allowed"]
            assert all(not h["direct_ids"] for h in r["hippo_rows"] if h["gate_blocked"])
            if role:
                assert q["status"] == ("bound_request" if row["split"] == "train" else "native_fallback")
            assert row["selected_ticks"] <= row["executed_ticks"]
        compact[mode] = {"train_ticks": arm["physical_training_ticks"],
            "geometry": arm["role_geometry"], "ca3": arm["readout_pole_statuses"],
            "discrimination": arm["discrimination"],
            "free": {k: {"response": p["response"],
                      "prep": {f:p["role_preparation"][f] for f in
                               ("prep_hippo_ticks","prep_allowed","prep_direct_recall_ticks","prep_consumed_windows")},
                      "first_sources": {s: v["state"] for s,v in p["first"]["sources"].items()}
                                       if p["first"] else None,
                      "episodic_status": p["first"]["sources"]["episodic"]["retrieval_status"] if p["first"] else None}
                     for k,p in arm["recall"].items()}}
    result["theta_base_means"] = theta
    directory = Path(os.environ.get("WAVE51_REPORT_DIR", str(tmp_path)))
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "role_address.json").write_text(json.dumps(result, indent=2, ensure_ascii=False,
            allow_nan=False) + "\n", encoding="utf-8")
    print("WAVE51_ROLE_ADDRESS " + json.dumps(compact, ensure_ascii=False, allow_nan=False))
