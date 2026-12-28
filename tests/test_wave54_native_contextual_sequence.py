"""Actual native causal silence probe, matched sequence credit, and replay audit."""
import json
import os
from pathlib import Path

from test_trace_first_trainer import tiny
from test_wave45_native_memory_resilience import isolate_fixture_rng
from test_wave50_native_context_learning import _reversible_fixture
from tools.probes.context_learning import run_context_learning
from tools.probes.contextual_sequence import ARMS
from tools.probes.memory_consolidation import panel_sha256
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.token_balance import current_training_scope
from ziwago.organism.recall_probe import current_probe
from ziwago.memory.adaptive_theta import current_theta_preparation


def test_native_contextual_sequence_and_bounded_ahp_feedback(tiny,tmp_path):
    corpus,keys,protected = _reversible_fixture(tiny,tmp_path)
    tiny._neuromod_reference = dict(tiny._raw_neuromod_gains())
    path = tmp_path / "wave54-anchor.pt"
    anchor = save_trace_anchor(tiny,path)
    initial = export_native_bundle(tiny)
    theta = [float(c.pyr.theta_base.mean()) for c in tiny.moe_cortex.columns]
    assert all(t != -80. for t in theta)
    result = run_context_learning(tiny,corpus,keys,protected,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(protected),anchor_path=path,
        anchor_receipt=anchor,disposable=True,max_tokens=4,compare_contextual_sequence=True,
        max_train_ticks=1024,max_eval_ticks=8192,max_seconds=300.)
    assert export_native_bundle(tiny)["export_sha256"] == initial["export_sha256"]
    assert current_training_scope(tiny) is None and current_probe(tiny) is None
    assert current_theta_preparation(tiny.life.hippo) is None
    arm = result["arms"]["fixed"]
    exp = arm["contextual_sequence"]
    assert result["source_restored"] and exp["source_restored"] and exp["matched_training_ticks"]
    assert not result["release_permitted"] and not exp["release_permitted"]
    causal = exp["silence_localization"]
    assert set(causal["recall"]) == {"baseline","ahp_block_080","gaba_tonic_075"}
    for name,panel in causal["recall"].items():
        assert set(panel) == set(arm["recall"])
        for row in panel.values():
            act = row["wave54_probe"]["actuator_rows"]
            assert bool(act) is (name != "baseline")
            assert all(a["field"] == ("ahp_block" if name == "ahp_block_080" else "gaba_tonic") for a in act)
    assert set(exp["arms"]) == set(ARMS)
    for name,a in exp["arms"].items():
        full,mode = ARMS[name]
        assert (a["full_sequence"],a["physiology_mode"]) == (full,mode)
        assert len(a["lessons"]) == 6 and len(a["rounds"]) == 3
        assert a["credit"]["onset"]["teacher_requested"] == 6
        assert a["credit"]["continuation"]["teacher_requested"] == (12 if full else 0)
        assert a["credit"]["eos"]["teacher_requested"] == (6 if full else 0)
        assert a["credit"]["onset"].get("scored",0) > 0
        for lesson in a["lessons"]:
            assert lesson["query_ticks"] == 8 and lesson["ticks"] == 16
            assert lesson["hippo_dg_ca3_before"] == lesson["hippo_dg_ca3_after"]
            assert all(not p["applied"] for p in lesson["prep_physiology"])
            assert len(lesson["positions"]) == len(lesson["targets"]) == 4
            assert lesson["targets"][-1] == tiny.eos_token_id
            for i,pos in enumerate(lesson["positions"]):
                assert pos["teacher_enabled"] is (full or i == 0)
                assert len(pos["physical"]) == len(pos["physiology"]) == pos["ticks"] == 2
                assert [p["tick"] for p in pos["physiology"]] == [p["tick_id"] for p in pos["physical"]]
                if not pos["teacher_enabled"]:
                    assert pos["receipt"]["loss"] is None and not pos["replay_admitted"]
                for p in pos["physiology"]:
                    if p["applied"]:
                        assert mode != "observe" and p["reason"] == "eligible"
                        assert p["source_tick"] == p["tick"]-1 and p["plastic"] and p["atp_min"] >= .75
                        if mode == "ahp_feedback":
                            assert p["applied_ahp"] and not p["applied_pump"] and p["applied_ahp_block"] == .8
                        else:
                            assert p["applied_pump"] and not p["applied_ahp"]
                            assert all(z["actual_ca_scale"] == 8. and z["unit_cost"] == 4.
                                and z["pump_load"] == 4.*z["extra_ca_removed"] for z in p["outcomes"])
        if mode == "observe":
            assert a["applied_ticks"] == 0
        if mode == "calcium_feedback":
            assert a["applied_ticks"] > 0 and a["pump_extra_ca_removed"] > 0
            assert a["pump_load"] > 0
        for label in ("awake_hold","sleep"):
            waits = a["retention"][label]["cycles"]
            assert 0 < len(waits) <= 2
            for w in waits:
                assert sum(w["phase_ticks"].values()) == 8
                assert w["recall"] is not None if w["end_phase"] == "awake" else w["recall"] is None
                for presentation in w["queue_provenance"]["new_presentation_ids_removed"]:
                    assert presentation.startswith("wave54/")
                if w["replay_attempts"]:
                    assert w["replay_audit"]["events"] == w["replay_attempts"]
        assert a["retention"]["sleep"]["start_sha256"] == a["retention"]["awake_hold"]["start_sha256"]
    # Before position zero, the extent of future credit has no influence.
    for a,b in (("onset_native","sequence_native"),("onset_feedback","sequence_feedback"),("onset_calcium","sequence_calcium")):
        x,y = (exp["arms"][n]["lessons"][0]["positions"][0] for n in (a,b))
        for field in ("score_sha256","input_sha256","receipt","physiology","ticks"):
            assert x[field] == y[field]
    result["theta_base_means"] = theta
    directory = Path(os.environ.get("WAVE54_REPORT_DIR",str(tmp_path)))
    directory.mkdir(parents=True,exist_ok=True)
    (directory/"contextual_sequence.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("WAVE54_SEQUENCE "+json.dumps({"ticks":exp["total_physical_ticks"],
        "matched_retention_cycles":exp["matched_retention_cycles"],
        "causal":{a:{k:{"status":r["status"],"stage":r["first_stage"],"response":r["response"]} for k,r in p.items()} for a,p in causal["recall"].items()},
        "arms":{k:{"credit":a["credit"],"applied_ticks":a["applied_ticks"],
            "rounds":[{x:{"status":r["status"],"response":r["response"],"continuation":r["wave54_continuation"]} for x,r in e["recall"].items()} for e in a["rounds"]],
            "retention":{v:[{x:w[x] for x in ("natural_cycle","awake_control_valid","replay_attempts","queue_provenance","delta_from_trained")} for w in s["cycles"]] for v,s in a["retention"].items()}} for k,a in exp["arms"].items()}},ensure_ascii=False,allow_nan=False))
