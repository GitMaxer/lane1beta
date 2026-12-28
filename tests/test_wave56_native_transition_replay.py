"""Actual native content-transition credit, queue capture and longer retention."""
import json
import os
from pathlib import Path
from test_trace_first_trainer import tiny
from test_wave45_native_memory_resilience import isolate_fixture_rng
from test_wave50_native_context_learning import _reversible_fixture
from tools.probes.context_learning import run_context_learning
from tools.probes.memory_consolidation import RetentionCase,panel_sha256
from tools.probes.transition_replay import WAITS
from ziwago.organism.transition_credit import MODES
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.token_balance import current_training_scope
from ziwago.organism.recall_probe import current_probe
from ziwago.scco.fresh_replay import current_fresh_replay


def test_native_transition_credit_and_replay_specificity(tiny,tmp_path):
    corpus,keys,protected=_reversible_fixture(tiny,tmp_path)
    # Pinned additional contrasting pair from a genuinely disjoint dev
    # component of the synthetic corpus; no evaluation reference is trained.
    a,b=next((a,b) for a,b in corpus.contrast_pairs("dev") if a.text==b.text)
    protected=(*protected,*(RetentionCase("dev-"+r.key,r.component_id,r.raw.prompt,(r.response,)) for r in (a,b)))
    tiny._neuromod_reference=dict(tiny._raw_neuromod_gains())
    path=tmp_path/"wave56-anchor.pt"
    anchor=save_trace_anchor(tiny,path)
    initial=export_native_bundle(tiny)["export_sha256"]
    result=run_context_learning(tiny,corpus,keys,protected,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(protected),anchor_path=path,
        anchor_receipt=anchor,disposable=True,max_tokens=4,compare_transition_credit=True,
        max_train_ticks=768,max_eval_ticks=8192,max_seconds=600.)
    assert export_native_bundle(tiny)["export_sha256"]==initial
    assert current_training_scope(tiny) is None and current_probe(tiny) is None and current_fresh_replay(tiny) is None
    exp=result["arms"]["fixed"]["transition_replay"]
    assert result["source_restored"] and exp["source_restored"] and exp["matched_training_ticks"]
    assert not result["release_permitted"] and not exp["release_permitted"]
    assert set(exp["arms"])==set(MODES)
    assert exp["matched_retention_cycles"]
    assert exp["total_physical_ticks"]==576
    assert len(result["before"])==6
    for name,a in exp["arms"].items():
        assert a["training_ticks"]==96 and len(a["lessons"])==6 and len(a["rounds"])==3
        for kind,n in (("onset",6),("distinct_transition",6),("shared_transition",6),("eos",6)):
            assert a["transition_credit"][kind]["planned"]==n
        assert a["transition_credit"]["distinct_transition"]["scored"]>0
        assert a["transition_credit"]["shared_transition"]["scored"]>0
        assert a["transition_credit"]["distinct_transition"]["contrast_applied"]>0 if name=="transition_contrast" else all(
            c["contrast_requested"]==0 for c in a["transition_credit"].values())
        for l in a["lessons"]:
            assert l["ticks"]==16 and l["hippo_dg_ca3_before"]==l["hippo_dg_ca3_after"]
            for p in l["positions"]:
                c=p["transition_credit"]
                assert 0<=c["applied_gain"]<=c["native_gain"]<=2.2 and .25<=c["gain_factor"]<=1.
                if c["scored"]:
                    assert p["target_rank"]>=1 and p["target_margin"]<=0
                    assert (p["target_rank"]==1)==(p["predicted_id"]==p["receipt"]["target_token_id"])
                else:
                    assert p["target_rank"] is None or not c["scored"]
                if c["native_contrast"]:
                    assert c["kind"]=="distinct_transition" and c["distractor"] is not None
                    assert c["native_contrast"]["foil_token_id"]==p["predicted_id"]
        assert set(a["retention"])==set(WAITS)
        assert len({r["start_sha256"] for r in a["retention"].values()})==1
        for mode,branch in a["retention"].items():
            assert len(branch["cycles"])==4
            all_captures=[c for w in branch["cycles"] for c in w["native_captures"]]
            assert len(all_captures)==sum(w["replay_attempts"] for w in branch["cycles"])
            for w in branch["cycles"]:
                assert sum(w["phase_ticks"].values())==8 and w["queue_provenance"]["removal_reconciled_with_attempts"]
                assert len(w["recall"])==6
                for c in w["native_captures"]:
                    assert c["predicted_l1"]>0 and c["audit"]["changes_outside_cue"]==0
                    assert c["audit"]["consumed_without_transfer"]==0
                    assert c["positive"] is (c["transfer"]["applied_transfer_l1"]>0)
                    assert any(e["tick"]==c["tick"] and e["permitted"] for e in w["energy"])
                    if c["selected"]=="fresh":
                        assert c["age_ticks"]==c["tick"]-c["admitted_tick"]>0
                        assert c["admitted_tick"]==a["fresh_cohort"][c["presentation_id"]]
                        m=c["specificity"]
                        assert {k:v for k,v in m.items() if k!="prior_address_positive"}==a["specificity"][c["presentation_id"]]
                    else:
                        assert c["specificity"] is None
            if mode=="awake_hold":
                assert not all_captures and not branch["positive_by_kind"]
            else:
                assert len(all_captures)>0
                assert sum(branch["positive_by_kind"].values())==branch["positive_by_cohort"].get("fresh",0)
    # Same state before any new transition-specific teacher decision.
    first=[a["lessons"][0]["positions"][0] for a in exp["arms"].values()]
    for k in ("score_sha256","input_sha256","receipt","physiology","gain"):
        assert all(p[k]==first[0][k] for p in first)
    directory=Path(os.environ.get("WAVE56_REPORT_DIR",str(tmp_path)))
    directory.mkdir(parents=True,exist_ok=True)
    (directory/"transition_replay.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("WAVE56_TRANSITION "+json.dumps({"ticks":exp["total_physical_ticks"],"matched_cycles":exp["matched_retention_cycles"],
        "arms":{k:{"credit":a["transition_credit"],
        "retention":{m:{"cohort":s["positive_by_cohort"],"kind":s["positive_by_kind"],"address":s["positive_by_address"]} for m,s in a["retention"].items()},
        "rounds":[{x:{"status":r["status"],"response":r["response"],"continuation":r["wave56_continuation"]} for x,r in rd["recall"].items()} for rd in a["rounds"]]} for k,a in exp["arms"].items()}},ensure_ascii=False))
