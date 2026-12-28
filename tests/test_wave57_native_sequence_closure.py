"""Real native sequence closure and longer matched retrospective waits."""
import json
import os
from pathlib import Path
from test_trace_first_trainer import tiny
from test_wave45_native_memory_resilience import isolate_fixture_rng
from test_wave50_native_context_learning import _reversible_fixture
from tools.probes.context_learning import run_context_learning
from tools.probes.memory_consolidation import RetentionCase,panel_sha256
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.token_balance import current_training_scope
from ziwago.organism.recall_probe import current_probe
from ziwago.scco.fresh_replay import current_fresh_replay


def _run(tiny,tmp_path,wide):
    corpus,keys,protected=_reversible_fixture(tiny,tmp_path)
    train={r.key:r for r in corpus.shard("train")}
    if wide:
        a,b=next((a,b) for a,b in corpus.contrast_pairs("train")
                 if a.text==b.text and a.component_id!=train[keys[0]].component_id)
        keys=(*keys,a.key,b.key)
    for split in (("dev","reserve") if wide else ("dev",)):
        a,b=next((a,b) for a,b in corpus.contrast_pairs(split) if a.text==b.text)
        protected=(*protected,*(RetentionCase(split+"-"+r.key,r.component_id,r.raw.prompt,(r.response,)) for r in (a,b)))
    families={train[k].component_id for k in keys}
    assert len(families)==(2 if wide else 1)
    assert not families.intersection(r.family_id for r in protected)
    tiny._neuromod_reference=dict(tiny._raw_neuromod_gains())
    path=tmp_path/"wave57-anchor.pt"
    anchor=save_trace_anchor(tiny,path)
    initial=export_native_bundle(tiny)["export_sha256"]
    result=run_context_learning(tiny,corpus,keys,protected,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(protected),anchor_path=path,
        anchor_receipt=anchor,disposable=True,max_tokens=4,compare_sequence_closure=True,
        max_train_ticks=2048,max_eval_ticks=20000,max_seconds=900.)
    assert export_native_bundle(tiny)["export_sha256"]==initial
    assert current_training_scope(tiny) is None and current_probe(tiny) is None and current_fresh_replay(tiny) is None
    exp=result["arms"]["fixed"]["sequence_closure"]
    assert result["source_restored"] and exp["source_restored"] and exp["matched_training_ticks"]
    assert not result["release_permitted"] and not exp["release_permitted"]
    assert set(exp["arms"])==({"wave56","closure_contrast"} if wide else {"wave56","closure_balance","closure_contrast"})
    cycles=6 if wide else 8
    assert exp["matched_retention_cycles"]
    per_arm=3*len(keys)*16
    assert exp["total_physical_ticks"]==len(exp["arms"])*(per_arm+3*cycles*8)
    assert len(result["before"])==len(keys)+len(protected)
    for name,a in exp["arms"].items():
        assert a["training_ticks"]==per_arm and len(a["lessons"])==3*len(keys)
        assert a["boundary_credit"]["surface_end"]["planned"]==3*len(keys)
        assert a["boundary_credit"]["eos"]["planned"]==3*len(keys)
        assert len(a["fresh_cohort"])>0
        for l in a["lessons"]:
            assert l["ticks"]==16 and l["hippo_dg_ca3_before"]==l["hippo_dg_ca3_after"]
            for p in l["positions"]:
                c,r=p["transition_credit"],p["receipt"]
                assert c["closure_mode"]==name and c["boundary"]==r["wave57_boundary"]
                assert .25<=c["wave56_gain_factor"]<=c["gain_factor"]<=1.
                assert c["applied_gain"]<=c["native_gain"]<=2.2
                if c["scored"]:
                    assert r["wave57_competition_margin"]==c["competition_margin"]
                    assert c["competition_margin"]>=0 if p["predicted_id"]==r["target_token_id"] else c["competition_margin"]<=0
                else:
                    assert r["wave57_competition_margin"] is None
                if name=="wave56" or c["boundary"]=="interior":
                    assert c["gain_factor"]==c["wave56_gain_factor"]
                    assert c["requested_fraction"]==c["wave56_requested_fraction"]
                if c["requested_fraction"]>c["wave56_requested_fraction"]:
                    assert name=="closure_contrast" and c["boundary_foil"] is not None
                    assert c["native_contrast"]["applied_fraction"]==.25
        assert set(a["retention"])=={"awake_hold","fresh_specific","fresh_closure"}
        assert len({r["start_sha256"] for r in a["retention"].values()})==1
        for mode,branch in a["retention"].items():
            assert len(branch["cycles"])==cycles
            positive=[c for w in branch["cycles"] for c in w["native_captures"] if c["positive"]]
            assert sum(branch["positive_by_lane"].values())==branch["positive_by_cohort"].get("fresh",0)
            for w in branch["cycles"]:
                assert sum(w["phase_ticks"].values())==8 and w["queue_provenance"]["removal_reconciled_with_attempts"]
                assert len(w["recall"])==len(keys)+len(protected)
                assert len(w["native_captures"])==w["replay_attempts"]
                for r in w["recall"].values():
                    e=r["wave57_closure"]
                    if e["available"]:
                        assert e["exact_closure"]==(r["status"]=="correct")
                for c in w["native_captures"]:
                    assert c["predicted_l1"]>0
                    assert c["audit"]["changes_outside_cue"]==c["audit"]["consumed_without_transfer"]==0
                    assert c["positive"] is (c["transfer"]["applied_transfer_l1"]>0)
                    assert any(e["tick"]==c["tick"] and e["permitted"] for e in w["energy"])
                    if c["selected"]=="fresh":
                        assert c["age_ticks"]==c["tick"]-c["admitted_tick"]>0
                        assert c["admitted_tick"]==a["fresh_cohort"][c["presentation_id"]]
                        assert {k:v for k,v in c["specificity"].items() if not k.startswith("prior_")}==a["specificity"][c["presentation_id"]]
                    else:
                        assert c["specificity"] is None
            if mode=="awake_hold":
                assert not positive and not branch["positive_by_lane"]
            else:
                assert len(positive)>0
    first=[a["lessons"][0]["positions"][0] for a in exp["arms"].values()]
    for k in ("score_sha256","input_sha256","receipt","physiology","gain"):
        assert all(p[k]==first[0][k] for p in first)
    result["fixture"]={"train_families":sorted(families),"protected_families":sorted({r.family_id for r in protected}),
                       "train_cases":len(keys),"protected_cases":len(protected)}
    directory=Path(os.environ.get("WAVE57_REPORT_DIR",str(tmp_path)))
    directory.mkdir(parents=True,exist_ok=True)
    label="multifamily" if wide else "focused"
    (directory/f"{label}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("WAVE57_"+label.upper()+" "+json.dumps({"physical_ticks":exp["total_physical_ticks"],
        "eval_ticks":result["eval_executed_ticks"],"arms":{k:{"boundary":a["boundary_credit"],
            "round_exact":[sum(r["status"]=="correct" for r in rd["recall"].values() if r["split"]=="train") for rd in a["rounds"]],
            "retention":{m:{"positive_by_lane":b["positive_by_lane"],
                "train_exact":[sum(r["status"]=="correct" for r in w["recall"].values() if r["split"]=="train") for w in b["cycles"]]}
                for m,b in a["retention"].items()}} for k,a in exp["arms"].items()}},ensure_ascii=False))


def test_native_focused_closure_eight_cycles(tiny,tmp_path):
    _run(tiny,tmp_path,False)


def test_native_multifamily_closure_six_cycles(tiny,tmp_path):
    _run(tiny,tmp_path,True)
