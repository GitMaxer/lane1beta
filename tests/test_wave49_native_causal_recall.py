"""Actual tiny Flat free recall and capacity sweep; not production checkpoint."""
import json
import os
from pathlib import Path

import pytest
import torch

from test_trace_first_trainer import tiny
from test_wave45_native_memory_resilience import isolate_fixture_rng
from test_wave47_native_memory_stress import prepare_sequential_fixture, sequential_fixture
from tools.probes.memory_consolidation import RetentionCase, panel_sha256
from tools.probes.memory_resilience import prepare_pressure, prepare_native_pairs, run_native_pressure
from tools.probes.causal_recall import capture_causal_recall
from ziwago.organism.recall_probe import ARMS, current_probe, competition_receipt
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.trace_anchor import save_trace_anchor


def _write(tmp_path, name, report, summary):
    directory = Path(os.environ.get("WAVE49_REPORT_DIR", str(tmp_path)))
    directory.mkdir(parents=True, exist_ok=True)
    (directory / (name + ".json")).write_text(json.dumps(report, ensure_ascii=False,
            indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("WAVE49_" + name.upper() + " " + json.dumps(summary, ensure_ascii=False, allow_nan=False))


def test_native_raw_competition_respects_vocabulary_ties_no_score_write():
    x = torch.tensor([.5, 1., 1., .2])
    before = x.clone()
    row = competition_receipt(x, [7, 9, 0, 2], 0, True)
    assert row["eos_rank"] == 2 and row["argmax_id"] == 9 and row["best_non_eos_id"] == 9
    assert row["eos_minus_best_non_eos"] == 0.
    assert torch.equal(x, before)
    assert not competition_receipt(x, [7, 9, 0, 2], 0, False)["available"]


def test_native_trained_tiny_free_recall_causal_arms(tiny, tmp_path):
    corpus, stages, panel, _, _ = prepare_sequential_fixture(tiny, tmp_path)
    # Native train only the first preregistered block. Measure subsequently
    # both its actual prompts and untouched protected prompts. No target is
    # provided to free generation.
    plan = prepare_pressure(corpus, stages[0], expected_corpus_sha256=corpus.manifest["records_sha256"])
    with tiny.evaluation_context(strict_content=True):
        pairs = prepare_native_pairs(tiny, plan, {tuple(tiny.encode_text(p.prompt)) for p in panel},
                                     {p.family_id for p in panel})
    tiny.life.cfg.replay_capacity = 8
    training = run_native_pressure(tiny, plan, pairs, 8, 256, lambda: None)
    assert training["scored_records"] > 0
    cases = (*panel, *(RetentionCase("trained-"+p.key, p.family_id, p.prompt, (p.response,))
                       for p in plan.pairs))
    anchor_path = tmp_path / "trained-tiny-wave49.pt"
    anchor = save_trace_anchor(tiny, anchor_path)
    before = export_native_bundle(tiny)["export_sha256"]
    result = capture_causal_recall(
        tiny, cases, expected_panel_sha256=panel_sha256(cases),
        anchor_path=anchor_path, anchor_receipt=anchor, disposable=True,
        max_tokens=3, max_executed_ticks=2048, max_seconds=180.)
    assert export_native_bundle(tiny)["export_sha256"] == before
    assert current_probe(tiny) is None
    assert result["report"]["source_restored"] and not result["report"]["release_permitted"]
    assert len(result["records"]) == len(cases)*len(ARMS)
    for row in result["records"]:
        assert row["selected_clock_ticks"] <= row["executed_ticks"]
        if row["arm"] in ("ahp_block_080", "gaba_tonic_075"):
            assert row["actuator_rows"], "No actual awake intervention"
            assert all(x["applied"] == .8 if row["arm"] == "ahp_block_080"
                       else x["applied"] == .75*x["native"] for x in row["actuator_rows"])
        first = row["localization"]["first"]
        if first and first["eventful"]:
            assert first["competition"]["available"]
            assert first["physical"] and any(f["zones"] for f in first["physical"])
    # Fail before a second tick on a deliberately insufficient hard tick
    # budget; verify that even the exceptional rollout restores exact state.
    with pytest.raises(TimeoutError, match="physical tick budget"):
        capture_causal_recall(tiny, cases, expected_panel_sha256=panel_sha256(cases),
                              anchor_path=anchor_path, anchor_receipt=anchor,
                              disposable=True, max_tokens=3, max_executed_ticks=1)
    assert export_native_bundle(tiny)["export_sha256"] == before and current_probe(tiny) is None
    result["training"] = training
    result["fixture"] = "tiny_synthetic_codec_native_training_two_pairs"
    _write(tmp_path, "causal", result, result["report"])


def test_native_wave48_capacity_sweep_same_anchor(tiny, tmp_path):
    prepared = prepare_sequential_fixture(tiny, tmp_path)
    before = export_native_bundle(tiny)["export_sha256"]
    reports = {}
    summary = {}
    for cap in (4, 8, 16, 32):
        report, _ = sequential_fixture(tiny, tmp_path, compare_allocation=True, capacity=cap, prepared=prepared)
        assert export_native_bundle(tiny)["export_sha256"] == before
        reports[str(cap)] = report
        summary[str(cap)] = {"status": report["status"],
            "pressure_observed": report["queue_pressure_observed"],
            "stage_matches": report["stress"]["stage_matches"],
            "arms": {a: [{"capacity": r["stage_training"]["capacity"],
                         "new_retained": r["stage_training"]["retained_pressure_events"],
                         "scored_events": r["stage_training"]["scored_events"],
                         "queue_before": r["queue_before"], "queue_after": r["queue_after"],
                         "replay_attempts": r["replay_attempts"], "l1": r["applied_transfer_l1"],
                         "allocation_reservations": r["stage_training"].get("allocation_reservations", 0)}
                        for r in x["cycles"]] for a, x in report["arms"].items()}}
    _write(tmp_path, "capacity", {"fixture": "tiny_native_matched_same_anchor", "reports": reports,
                                  "release_permitted": False}, summary)
