"""Actual native clock, role-conditioned recall and single-use SLL plasticity."""
import json
import os
from pathlib import Path

import pytest
import torch

from test_trace_first_trainer import tiny
from test_wave45_native_memory_resilience import isolate_fixture_rng
from test_wave50_native_context_learning import _reversible_fixture
from tools.probes.context_learning import run_context_learning, ADAPTIVE_ARMS
from tools.probes.memory_consolidation import panel_sha256
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.token_balance import current_training_scope
from ziwago.organism.recall_probe import current_probe
from ziwago.memory.adaptive_theta import current_theta_preparation
from ziwago.cortex.spiking_language import _redistribute_native_error
from ziwago.cognition.language.role_address import EXTRA_QUERY_PRESENTATIONS


def test_native_error_redistribution_math():
    # The exact tensor helper used by the native SLL after its forward stamp
    # is admitted, NOT a new scorer or a claim about a real organism's recall.
    scores = torch.tensor([.1, 1.4, .5, -.8])
    ce = -scores.softmax(0)
    ce[0] += 1.
    changed, receipt = _redistribute_native_error(ce, scores, 0, .35)
    assert changed[0] == ce[0]
    assert changed[1] < ce[1] and changed[2] > ce[2] and changed[3] > ce[3]
    assert torch.allclose(changed[1:].sum(), ce[1:].sum())
    assert receipt["foil_position"] == 1
    assert receipt["applied_fraction"] == .35
    ce_correct = -scores.softmax(0)
    ce_correct[1] += 1.
    untouched, corrected = _redistribute_native_error(ce_correct, scores, 1, .35)
    assert torch.equal(untouched, ce_correct) and corrected["applied_fraction"] == 0.


def _prep_receipt(q, *, adaptive, retry):
    r = q["theta_control"]
    assert r["adaptive"] is adaptive and r["retry"] is retry
    assert 0 <= r["completed_extra"] <= EXTRA_QUERY_PRESENTATIONS
    assert 0 <= r["deferred_associative"] <= int(retry)
    if not adaptive:
        assert r["completed_extra"] == EXTRA_QUERY_PRESENTATIONS
        assert r["stop_status"] == "fixed_budget"
    if r["completed_extra"] < EXTRA_QUERY_PRESENTATIONS:
        assert adaptive and r["stop_status"] == "verified_recall" and r["verified_episode_ids"]


def test_native_adaptive_theta_and_episodic_credit_factorial(tiny, tmp_path):
    corpus, keys, protected = _reversible_fixture(tiny, tmp_path)
    tiny._neuromod_reference = dict(tiny._raw_neuromod_gains())
    path = tmp_path / "wave52-anchor.pt"
    anchor = save_trace_anchor(tiny, path)
    initial = export_native_bundle(tiny)
    theta = [float(c.pyr.theta_base.mean()) for c in tiny.moe_cortex.columns]
    assert all(t != -80. for t in theta)
    result = run_context_learning(tiny, corpus, keys, protected,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(protected), anchor_path=path,
        anchor_receipt=anchor, disposable=True, max_tokens=4,
        compare_adaptive_theta=True, max_seconds=300.)
    assert export_native_bundle(tiny)["export_sha256"] == initial["export_sha256"]
    assert current_training_scope(tiny) is None and current_probe(tiny) is None
    assert current_theta_preparation(tiny.life.hippo) is None
    assert result["source_restored"] and not result["release_permitted"]
    assert set(result["arms"]) == set(ADAPTIVE_ARMS)
    compact = {}
    for name, arm in result["arms"].items():
        mode, credit = ADAPTIVE_ARMS[name]
        adaptive, retry = "adaptive" in mode, mode.endswith("_retry")
        assert arm["modules"] == ("spiking", "hippocampus", "dendritic")
        assert arm["credit"]["content"]["planned"] == 12
        assert arm["credit"]["eos"]["planned"] == 4
        assert arm["episodic_contrast_enabled"] is credit
        if not credit:
            assert arm["episodic_credit"]["applied_positions"] == 0
        for p in arm["presentations"]:
            _prep_receipt(p["query_preparation"], adaptive=adaptive, retry=retry)
            for receipt in p["receipts"]:
                c = receipt["wave52_credit"]
                assert c["enabled"] is credit
                if receipt["target_token_id"] == tiny.eos_token_id:
                    assert c["requested_fraction"] == 0.
                if c["requested_fraction"] > 0.:
                    assert c["verified_next_id"] == receipt["target_token_id"]
                    assert c["verified_episode_ids"]
        for case, p in arm["recall"].items():
            r = p["role_preparation"]
            q = r["query"]
            assert q["mode"] == mode
            _prep_receipt(q, adaptive=adaptive, retry=retry)
            ctl = q["theta_control"]
            assert r["prep_hippo_ticks"] >= 2 + ctl["completed_extra"]
            prep = [h for h in r["hippo_rows"] if h["tick"] <= q["end_tick"]]
            deferred = [h for h in prep if h["theta"].get("wave52_associative_deferred")]
            assert len(deferred) == ctl["deferred_associative"]
            assert all(not h["gate_blocked"] and not h["retrieval_consumed"]
                       and not h["direct_ids"] for h in deferred)
            assert all(not h["direct_ids"] for h in r["hippo_rows"] if h["gate_blocked"])
            assert r["prep_direct_recall_ticks"] <= r["prep_allowed"]
            if ctl["stop_status"] == "verified_recall":
                assert r["prep_direct_recall_ticks"] > 0
        compact[name] = {"training_ticks": arm["physical_training_ticks"],
            "credit": arm["episodic_credit"], "discrimination": arm["discrimination"],
            "train_prep": [p["query_preparation"]["theta_control"] for p in arm["presentations"]],
            "free": {k: {"response": p["response"],
                      "prep": p["role_preparation"]["query"]["theta_control"],
                      "direct": p["role_preparation"]["prep_direct_recall_ticks"],
                      "episodic": p["first"]["sources"]["episodic"]["retrieval_status"] if p["first"] else None}
                     for k,p in arm["recall"].items()}}
    rehearsal = result["arms"]["fixed"]["read_first_rehearsal"]
    assert rehearsal["source_restored"] and len(rehearsal["pairs"]) == 2
    for rows in rehearsal["pairs"].values():
        native, contrast = rows["native"], rows["contrast"]
        assert native["score_sha256"] == contrast["score_sha256"]
        assert native["input_sha256"] == contrast["input_sha256"]
        assert native["teacher_receipt"]["loss"] == contrast["teacher_receipt"]["loss"]
        assert native["initial_weights_sha256"] == contrast["initial_weights_sha256"]
        assert native["ticks"] == contrast["ticks"]
        if contrast["native_credit"] and contrast["native_credit"]["applied_fraction"] > 0:
            assert native["final_weights_sha256"] != contrast["final_weights_sha256"]
    compact["read_first_rehearsal"] = rehearsal
    result["theta_base_means"] = theta
    directory = Path(os.environ.get("WAVE52_REPORT_DIR", str(tmp_path)))
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "adaptive_theta_credit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False,
            allow_nan=False) + "\n", encoding="utf-8")
    print("WAVE52_ADAPTIVE_THETA " + json.dumps(compact, ensure_ascii=False, allow_nan=False))
