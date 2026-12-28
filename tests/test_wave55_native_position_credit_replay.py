"""Real teacher updates, NREM capture and prompt-only retention on exact branches."""
import json
import os
from pathlib import Path
from test_trace_first_trainer import tiny
from test_wave45_native_memory_resilience import isolate_fixture_rng
from test_wave50_native_context_learning import _reversible_fixture
from tools.probes.context_learning import run_context_learning
from tools.probes.memory_consolidation import panel_sha256
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.token_balance import current_training_scope
from ziwago.organism.recall_probe import current_probe
from ziwago.scco.fresh_replay import current_fresh_replay


def test_native_position_credit_and_fresh_replay(tiny,tmp_path):
    corpus,keys,protected=_reversible_fixture(tiny,tmp_path)
    tiny._neuromod_reference=dict(tiny._raw_neuromod_gains())
    path=tmp_path/"wave55-anchor.pt"
    anchor=save_trace_anchor(tiny,path)
    initial=export_native_bundle(tiny)["export_sha256"]
    result=run_context_learning(tiny,corpus,keys,protected,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(protected),anchor_path=path,
        anchor_receipt=anchor,disposable=True,max_tokens=4,compare_position_credit=True,
        max_train_ticks=512,max_eval_ticks=8192,max_seconds=300.)
    assert export_native_bundle(tiny)["export_sha256"] == initial
    assert current_training_scope(tiny) is None and current_probe(tiny) is None
    assert current_fresh_replay(tiny) is None
    exp=result["arms"]["fixed"]["position_credit_replay"]
    assert result["source_restored"] and exp["source_restored"] and exp["matched_training_ticks"]
    assert not result["release_permitted"] and not exp["release_permitted"]
    assert set(exp["arms"]) == {"native","position_aware"}
    native,aware=(exp["arms"][k] for k in ("native","position_aware"))
    assert native["training_ticks"] == aware["training_ticks"] == 96
    for name,a in exp["arms"].items():
        assert len(a["lessons"])==6 and len(a["rounds"])==3
        assert len(a["fresh_cohort"])>0
        assert a["credit"]["onset"]["teacher_requested"] == 6
        assert a["credit"]["continuation"]["teacher_requested"] == 12
        assert a["credit"]["eos"]["teacher_requested"] == 6
        controls=[p["position_credit"] for l in a["lessons"] for p in l["positions"]]
        assert all(.25<=c["factor"]<=1 and 0<=c["applied_gain"]<=c["native_gain"]<=2.2 for c in controls)
        assert all(c["enabled"] is (name=="position_aware") for c in controls)
        assert all(c["factor"]==1 for c in controls) if name=="native" else any(c["factor"]<1 for c in controls)
        assert all(l["hippo_dg_ca3_before"]==l["hippo_dg_ca3_after"] for l in a["lessons"])
        assert len({r["start_sha256"] for r in a["retention"].values()})==1
        for mode,branch in a["retention"].items():
            for w in branch["cycles"]:
                assert sum(w["phase_ticks"].values())==8
                assert w["queue_provenance"]["removal_reconciled_with_attempts"]
                assert len(w["native_captures"])==w["replay_attempts"]
                if mode=="awake_hold":
                    assert not w["native_captures"] and not w["native_scans"]
                for c in w["native_captures"]:
                    assert c["predicted_l1"]>0
                    assert c["audit"]["changes_outside_cue"]==0
                    assert c["audit"]["consumed_without_transfer"]==0
                    assert c["positive"] is (c["transfer"]["applied_transfer_l1"]>0)
                    assert any(e["tick"]==c["tick"] and e["permitted"] for e in w["energy"])
                    if c["selected"]=="fresh":
                        assert c["admitted_tick"]==a["fresh_cohort"][c["presentation_id"]]
                        assert c["age_ticks"]==c["tick"]-c["admitted_tick"]>0
    # Prior receipt controls never influence the first native prediction.
    x,y=(a["lessons"][0]["positions"][0] for a in (native,aware))
    for k in ("score_sha256","input_sha256","receipt","physiology","gain"):
        assert x[k]==y[k]
    directory=Path(os.environ.get("WAVE55_REPORT_DIR",str(tmp_path)))
    directory.mkdir(parents=True,exist_ok=True)
    (directory/"position_credit_replay.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("WAVE55_POSITION "+json.dumps({"ticks":exp["total_physical_ticks"],"matched_cycles":exp["matched_retention_cycles"],
        "arms":{k:{"credit":a["credit"],"fresh":len(a["fresh_cohort"]),
            "retention":{m:s["positive_by_cohort"] for m,s in a["retention"].items()},
            "rounds":[{x:{"status":r["status"],"response":r["response"],"continuation":r["wave55_continuation"]}
                for x,r in rd["recall"].items()} for rd in a["rounds"]]} for k,a in exp["arms"].items()}},ensure_ascii=False))
