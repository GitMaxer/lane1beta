"""Actual tiny Flat SLL lessons, replay admission, matched physical retention."""
import json
import os
from pathlib import Path

from test_trace_first_trainer import tiny
from test_wave45_native_memory_resilience import isolate_fixture_rng
from test_wave50_native_context_learning import _reversible_fixture
from tools.probes.context_learning import run_context_learning
from tools.probes.memory_consolidation import panel_sha256
from tools.probes.read_first_consolidation import FACTOR_ARMS
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.token_balance import current_training_scope
from ziwago.organism.recall_probe import current_probe
from ziwago.memory.adaptive_theta import current_theta_preparation


def test_native_read_first_factorial_sequence_and_retention(tiny, tmp_path):
    corpus, keys, protected = _reversible_fixture(tiny, tmp_path)
    tiny._neuromod_reference = dict(tiny._raw_neuromod_gains())
    path = tmp_path / "wave53-anchor.pt"
    anchor = save_trace_anchor(tiny, path)
    initial = export_native_bundle(tiny)
    theta = [float(c.pyr.theta_base.mean()) for c in tiny.moe_cortex.columns]
    assert all(t != -80. for t in theta)
    result = run_context_learning(tiny, corpus, keys, protected,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(protected), anchor_path=path,
        anchor_receipt=anchor, disposable=True, max_tokens=4,
        compare_read_first=True, max_train_ticks=512, max_seconds=300.)
    assert export_native_bundle(tiny)["export_sha256"] == initial["export_sha256"]
    assert current_training_scope(tiny) is None and current_probe(tiny) is None
    assert current_theta_preparation(tiny.life.hippo) is None
    arm = result["arms"]["fixed"]
    report = arm["read_first_consolidation"]
    assert result["source_restored"] and report["source_restored"]
    assert not result["release_permitted"] and not report["release_permitted"]
    assert set(report["factor_arms"]) == set(keys)
    for key, rows in report["factor_arms"].items():
        assert set(rows) == set(FACTOR_ARMS)
        assert len({r["initial_weights_sha256"] for r in rows.values()}) == 1
        for name, row in rows.items():
            assert (row["reward_after"], row["prep_plastic"]) == FACTOR_ARMS[name]
            assert row["query_ticks"] == 8 and row["ticks"] >= row["query_ticks"]
            assert not row["contrast_enabled"] and not row["replay_admitted"]
            if not row["prep_plastic"]:
                assert row["hippo_dg_ca3_before"] == row["hippo_dg_ca3_after_prep"]
    # Same prompt, teacher event and read-only state before the first lesson.
    a,b = (report["sequences"][k] for k in ("native", "contrast"))
    for field in ("score_sha256", "input_sha256", "gain", "ticks", "teacher_receipt"):
        assert a["lessons"][0][field] == b["lessons"][0][field]
    for name, seq in report["sequences"].items():
        assert len(seq["lessons"]) == 6 and len(seq["rounds"]) == 3
        assert [r["key"] for r in seq["lessons"]] == list(keys)*3
        assert any(row["teacher_receipt"]["loss_status"] == "scored" for row in seq["lessons"])
        for row in seq["lessons"]:
            assert row["reward_after"] and not row["prep_plastic"]
            assert row["contrast_enabled"] is (name == "contrast")
            assert row["hippo_dg_ca3_before"] == row["hippo_dg_ca3_after_prep"]
            if row["replay_admitted"]:
                assert row["teacher_receipt"]["loss_status"] == "scored"
        sleep, hold = (seq["retention"][k] for k in ("sleep", "awake_hold"))
        assert sleep["ticks"] == hold["ticks"] == 8
        assert sleep["start_sha256"] == hold["start_sha256"]
        assert sleep["initial_weights_sha256"] == hold["initial_weights_sha256"]
        # Incomplete cycles are reported as such, never silently forced.
        for wait in (sleep, hold):
            assert sum(wait["phase_ticks"].values()) == 8
            if wait["end_phase"] == "awake":
                assert set(wait["recall"]) == set(arm["recall"])
            else:
                assert wait["recall"] is None
    result["theta_base_means"] = theta
    directory = Path(os.environ.get("WAVE53_REPORT_DIR", str(tmp_path)))
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "read_first_retention.json").write_text(json.dumps(result, indent=2,
        ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print("WAVE53_READ_FIRST " + json.dumps({"physical_ticks": report["total_physical_ticks"],
        "matched_retention_cycles": report["matched_retention_cycles"],
        "factor": {k: {a: {"status": v["direct_status"], "eligibility": v["eligibility"]["status"],
            "loss": v["teacher_receipt"]["loss"]} for a,v in rows.items()} for k,rows in report["factor_arms"].items()},
        "sequence": {k: {"losses": [r["teacher_receipt"]["loss"] for r in s["lessons"]],
                         "replay_admitted": sum(r["replay_admitted"] for r in s["lessons"]),
                         "rounds": [r["delta_from_baseline"] for r in s["rounds"]],
                         "retention": {a: {x: w[x] for x in ("phase_ticks", "natural_cycle",
                            "awake_control_valid", "replay_attempts", "delta_from_trained")}
                            for a,w in s["retention"].items()}} for k,s in report["sequences"].items()}},
        ensure_ascii=False, allow_nan=False))
