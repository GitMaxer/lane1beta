"""Wave47 native measurements with explicitly synthetic miniature fixtures.

CI prints actual observations and persists detailed JSON. This is not a
trained-checkpoint language benchmark; no scores are fabricated.
"""
import json
import os
from collections import defaultdict
from pathlib import Path

import torch

from test_scco_integration import reduced
from test_trace_first_trainer import tiny
from test_wave45_native_memory_resilience import isolate_fixture_rng, _enable, _credit, _seed_ready
from test_wave46_native_memory_homeostasis import _tiny_anchor
from tools.prepare_trace_corpus import synthetic_rows
from tools.probes.memory_consolidation import RetentionCase, panel_sha256, HOMEOSTASIS_ARMS, ALLOCATION_ARMS
from tools.probes.memory_stress import run_stress_experiment
from ziwago.cognition.language import trace_corpus as tc
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.scco.replay_resilience import queue_coverage


def _write_report(tmp_path, name, report, summary):
    directory = Path(os.environ.get("WAVE47_REPORT_DIR", str(tmp_path)))
    directory.mkdir(parents=True, exist_ok=True)
    (directory / (name + ".json")).write_text(json.dumps(report, ensure_ascii=False,
            indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("WAVE47_" + name.upper() + " " + json.dumps(summary, ensure_ascii=False, allow_nan=False))


def prepare_sequential_fixture(tiny, tmp_path, *, engineered_threshold=True):
    # Explicit fixture with shortened natural sleep dwell, tiny synthetic
    # vocabulary/VSA, no production weights. No seeding of replay tags here.
    _, _, _, path, anchor = _tiny_anchor(tiny, tmp_path, short_phases=True,
                                          engineered_threshold=engineered_threshold)
    rows = list(synthetic_rows(4))
    for i, row in enumerate(rows):
        row["split"] = ("train", "train", "dev", "reserve")[i//4]
    corpus = tc.compile_records(rows, tiny.encode_text, tokenizer_sha256=tiny.tokenizer_sha256)
    by_family = defaultdict(list)
    for record in corpus.shard("train"):
        by_family[record.component_id].append(record.key)
    stages = tuple(tuple(keys[:2]) for keys in sorted(by_family.values()))
    assert len(stages) == 2 and sum(map(len, stages)) == 4
    panel = (RetentionCase("protected-a", "protected-family-a", "What neurons", ("integrate",)),
             RetentionCase("protected-b", "protected-family-b", "What water", ("flows",)))
    return corpus, stages, panel, path, anchor


def sequential_fixture(tiny, tmp_path, *, compare_allocation=False, capacity=2, prepared=None):
    corpus, stages, panel, path, anchor = (prepare_sequential_fixture(tiny, tmp_path)
                                          if prepared is None else prepared)
    before = export_native_bundle(tiny)["export_sha256"]
    report = run_stress_experiment(
        tiny, corpus, stages, panel,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(panel), anchor_path=path,
        anchor_receipt=anchor, disposable=True, capacity=capacity, sleep_ticks=8,
        max_tokens=3, max_training_ticks=256, max_seconds=180.,
        compare_allocation=compare_allocation)
    assert report["source_restored"] and not report["release_permitted"]
    assert report["stress"]["matched_initial_training"]
    assert report["cycle_screen"]["matched_natural_cycles"]
    assert report["control_clear"]
    assert set(report["arms"]) == set(ALLOCATION_ARMS if compare_allocation else HOMEOSTASIS_ARMS)
    for a, arm in report["arms"].items():
        assert len(arm["cycles"]) == 2
        for i, cycle in enumerate(arm["cycles"]):
            assert cycle["natural_cycle"] and cycle["physical_ticks"] == 8
            assert [r["key"] for r in cycle["stage_training"]["pair_receipts"]] == list(stages[i])
            assert len(cycle["train_recall"]) == 4
            assert set(cycle["protected_after_pressure"]) == {p.case_id for p in panel}
    assert export_native_bundle(tiny)["export_sha256"] == before
    def compact(row):
        return {k: {"status": v["status"], "response": v.get("response"), "reason": v.get("finish_reason",v.get("reason"))}
                for k, v in row.items()}
    summary = {
        "fixture": "tiny_native_short_dwell_synthetic_codec_no_seeded_tags",
        "status": report["status"], "source_restored": report["source_restored"],
        "initial_training_matched": report["stress"]["matched_initial_training"],
        "stage_matches": report["stress"]["stage_matches"],
        "cycle_screen_status": report["cycle_screen"]["status"],
        "protected_known_at_baseline": report["stress"]["protected_known_at_baseline"],
        "baseline": compact(report["baseline"]),
        "arms": {
            a: {"stages": [{
                "training_ticks": r["stage_training"]["physical_ticks"],
                "scored_records": r["stage_training"]["scored_records"],
                "scored_events": r["stage_training"]["scored_events"],
                "retained_pressure_events": r["stage_training"]["retained_pressure_events"],
                "evicted_existing": r["stage_training"]["evicted_existing"],
                "rejected_incoming": r["stage_training"]["rejected_incoming"],
                "sleep_ticks": r["physical_ticks"], "phase_ticks": r["phase_ticks"],
                "replay_attempts": r["replay_attempts"],
                "transfer_l1": r["applied_transfer_l1"],
                "positive_located_captures": r["positive_located_captures"],
                "energy_min": r["min_zone_atp"],
                "homeostasis_reasons": r["homeostasis"].get("reasons", {}),
                "protected_after_training": compact(r["protected_after_pressure"]),
                "protected_after_sleep": compact(r["recall"]),
            } for r in arm["cycles"]],
                "ever_acquired": len(report["stress"]["profiles"][a]["ever_acquired_train_keys"]),
                "protected_losses": report["stress"]["profiles"][a]["first_protected_losses"]}
            for a, arm in report["arms"].items()},
    }
    return report, summary


def test_native_sequential_training_sleep_measured(tiny, tmp_path):
    report, summary = sequential_fixture(tiny, tmp_path)
    _write_report(tmp_path, "sequential", report, summary)


def _energy_arm(seed, low, homeostatic):
    c = reduced(seed)
    life, chem = c.life, c.chemistry
    _enable(life, True)
    life.cfg.replay_capacity = 4
    for i, name in enumerate(("a", "b", "c", "d")):
        _credit(c, name, float(i+1))
    # Synthetic tag and affine cue fixture. The physical selection/capture
    # uses native tick; no monkeypatched transfer or fabricated statistics.
    _seed_ready(c)
    chem.request_sleep()
    life.last_replay_ms = life.last_replay_scan_ms = -1000.
    # Exact same initial replay queue and local weight/tag state before
    # energy manipulation and controller flag; other owners seeded equally.
    pre = data_sha256({"queue": life.replay, "clock": int(chem.tick),
                       "weights": [(col.w_ff.w_slow, col.w_ff.w_fast, col.w_ff.tag)
                                   for col in c.moe_cortex.columns]})
    life.cfg.replay_homeostasis_enabled = homeostatic
    cue = torch.zeros(64)
    windows = []
    for initial_atp in ((.05 if low else .95), .95):
        # Exogenous paired two-window ATP challenge; not natural recovery.
        chem.zone_atp.fill_(initial_atp)
        chem.zone_ado.zero_()
        life.sleep_report = {}
        start = int(chem.tick)
        min_atp = 1.
        for _ in range(4):
            life.tick(c, cue)
            min_atp = min(min_atp, float(chem.zone_atp.min()))
        assert int(chem.tick)-start == 4 and chem.phase == "nrem"
        rep = life.sleep_report
        tagged = rep.get("cortical_tagged_replay", {})
        audit = rep.get("cortical_tagged_replay_audit", {})
        assert audit.get("consumed_without_transfer", 0) == 0
        assert audit.get("changes_outside_cue", 0) == 0
        windows.append({
            "manipulated_initial_atp": initial_atp, "four_tick_min_atp": min_atp,
            "ticks": 4, "queue": queue_coverage(life.replay),
            "attempts": tagged.get("events", 0), "transfer_l1": tagged.get("applied_transfer_l1", 0.),
            "governor": rep.get("cortical_replay_homeostasis", {}).get("reasons", {}),
            "audit": audit, "qualification": rep.get("cortical_replay_qualification", {}),
        })
    return {"pre_sha256": pre, "windows": windows}


def test_paired_native_energy_challenge_measured(tmp_path):
    # Preregistered 3 seeds x 2 energy schedules x 2 replay policies.
    # Reduced actual Flat; no production checkpoint or learned recall.
    rows = {}
    for seed in (4701, 4702, 4703):
        arms = {}
        for low in (False, True):
            for homeo in (False, True):
                name = ("low" if low else "healthy") + ("_homeostatic" if homeo else "_resilient")
                arms[name] = _energy_arm(seed, low, homeo)
        assert len({a["pre_sha256"] for a in arms.values()}) == 1
        block = arms["low_homeostatic"]["windows"][0]
        assert block["attempts"] == 0 and block["transfer_l1"] == 0
        assert block["governor"] == {"energy_hold": 4}
        assert block["queue"]["records"] == 4
        rows[str(seed)] = arms
    sums = {}
    for a in next(iter(rows.values())):
        groups = [row[a]["windows"] for row in rows.values()]
        sums[a] = [{
            "attempts": sum(g[i]["attempts"] for g in groups),
            "transfer_l1": sum(g[i]["transfer_l1"] for g in groups),
            "queue_records": sum(g[i]["queue"]["records"] for g in groups),
            "energy_holds": sum(g[i]["governor"].get("energy_hold", 0) for g in groups),
        } for i in range(2)]
    report = {"fixture": "native_reduced_synthetic_tags_controlled_ATP_reset",
              "seeds": rows, "matched_local_preintervention_sha256": True,
              "aggregate": sums, "release_permitted": False}
    _write_report(tmp_path, "energy", report,
                  {"fixture": report["fixture"], "seed_count": len(rows),
                   "matched_local_preintervention_sha256": True, "aggregate": sums})
