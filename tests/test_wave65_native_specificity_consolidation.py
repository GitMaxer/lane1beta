"""Independent physical Wave65 fixtures and native disjoint write contracts."""
import json
import os
from pathlib import Path
import pytest
import torch

from test_trace_first_trainer import tiny
from test_wave45_native_memory_resilience import isolate_fixture_rng
from test_wave50_native_context_learning import _reversible_fixture
from tools.probes.context_learning import run_context_learning
from tools.probes.memory_consolidation import RetentionCase,panel_sha256
from tools.probes.residual_learning import SPECIFICITY_CAPACITY,AGREEMENT_ARMS,MATCHED_CAP,matched_specificity_comparison
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.token_balance import current_training_scope
from ziwago.organism.recall_probe import current_probe
from ziwago.organism.episodic_residual import ARMS
from ziwago.scco.fresh_replay import current_fresh_replay
from ziwago.scco.replay_budget import release_with_lead
from ziwago.scco.replay_mass import MASS_CAP,MASS_TOL
from ziwago.scco.replay_pacing import released_mass
from ziwago.scco.specificity_consolidation import SUPPORT_FRACTION,LEDGER_TOL


def _run(tiny,tmp_path,replication):
    if replication:
        from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
        from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
        tiny.moe_cortex=SparselyGatedCorticalMoE(2,128,64,seed=29)
        tiny.spiking_language_loop=CoincidenceLanguageLoop(tiny.moe_cortex,seed=30)
        tiny.spiking_language_loop.ensure_tokens(list(range(32)))
    corpus,keys,protected=_reversible_fixture(tiny,tmp_path)
    train={r.key:r for r in corpus.shard("train")}
    a,b=next((a,b) for a,b in corpus.contrast_pairs("train")
             if a.text==b.text and a.component_id!=train[keys[0]].component_id)
    keys=(*keys,a.key,b.key)
    for split in ("dev","reserve"):
        a,b=next((a,b) for a,b in corpus.contrast_pairs(split) if a.text==b.text)
        protected=(*protected,*(RetentionCase(split+"-"+r.key,r.component_id,r.raw.prompt,(r.response,)) for r in (a,b)))
    families={train[k].component_id for k in keys}
    assert len(families)==2 and not families.intersection(r.family_id for r in protected)
    tiny._neuromod_reference=dict(tiny._raw_neuromod_gains())
    path=tmp_path/"wave65-anchor.pt"
    anchor=save_trace_anchor(tiny,path)
    initial=export_native_bundle(tiny)["export_sha256"]
    result=run_context_learning(tiny,corpus,keys,protected,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(protected),anchor_path=path,
        anchor_receipt=anchor,disposable=True,max_tokens=4,compare_specificity_consolidation=True,
        max_train_ticks=4096,max_eval_ticks=32768,max_seconds=1200.)
    assert export_native_bundle(tiny)["export_sha256"]==initial
    assert current_training_scope(tiny) is None and current_probe(tiny) is None and current_fresh_replay(tiny) is None
    assert result["schema"]=="ziwago.native_specificity_consolidation.v1"
    exp=result["arms"]["fixed"]["specificity_consolidation"]
    assert result["source_restored"] and exp["source_restored"]
    assert exp["contact_allocation"]=="post_priority_actual_fresh_fraction"
    assert not result["release_permitted"] and not exp["release_permitted"]
    assert exp["matched_retention_cycles"] and exp["total_physical_ticks"]==128+3*64+8*6*8
    a=exp["experiment"]
    assert a["acquisition_ticks"]==128 and len(a["acquisition_lessons"])==8 and a["bank"]["sealed"]
    assert a["bank"]["addresses"]<=64
    for entry in a["bank"]["entries"]:
        assert all(s["tick"]<=a["seal_tick"] and s["activity_sha256"]==s["actual_activity_sha256"] for s in entry["samples"])
    assert set(a["learning_arms"])==set(AGREEMENT_ARMS)
    assert len({b["start_sha256"] for b in a["learning_arms"].values()})==1
    for arm,b in a["learning_arms"].items():
        assert b["training_ticks"]==64 and len(b["lessons"])==4 and set(b["trained"]["panels"])==set(ARMS)
        for l in b["lessons"]:
            assert l["hippo_dg_ca3_before"]==l["hippo_dg_ca3_after"]
            for p in l["positions"]:
                r=p["wave61_residual_learning"]
                assert r["prefix"]==p["receipt"]["prefix_ids"] and r["input_sha256"]==p["input_sha256"]
                assert r["physical_ticks"]==[f["tick_id"] for f in p["physical"]]
                assert r["credited_ticks"]<=len(r["eligibility"])<=p["ticks"]
                assert "codec" not in r["residual"]  # Wave62 teacher held fixed.
        assert b["awake_hold"]["applied_transfer_l1"]==0
        assert all(w["awake_control_valid"] and w["replay_attempts"]==0 for w in b["awake_hold"]["cycles"])
    evidence={p["receipt"]["wave57_presentation_id"]:p["wave63_contacts"]
              for l in [*a["acquisition_lessons"],*a["learning_arms"][AGREEMENT_ARMS[0]]["lessons"]]
              for p in l["positions"] if p["replay_admitted"]}
    assert evidence
    for pid,r in evidence.items():
        assert pid==r["presentation_id"] and r["columns"] and all(c["tick"]<=r["admitted_tick"] for c in r["columns"])
    branches=a["capacity_branches"]
    assert set(branches)==set(SPECIFICITY_CAPACITY)
    assert len({b["start_sha256"] for b in branches.values()})==1
    for mode,b in branches.items():
        cap=MATCHED_CAP if mode.startswith("matched_") else MASS_CAP
        assert b["mass_cap"]==cap
        constrained=mode.endswith("specificity")
        cumulative=previous_release=post_total=support_total=0.
        for w in b["cycles"]:
            assert w["natural_cycle"] and sum(w["phase_ticks"].values())==8 and w["recall"] is not None
            assert w["queue_provenance"]["removal_reconciled_with_attempts"]
            release=w["release"]; base=released_mass(cap,w["cycle"],6)
            assert previous_release<=release["released_cap"]<=cap
            assert base<=release["released_cap"]<=base+(.5*cap/6 if w["cycle"]<6 else 0.)+MASS_TOL
            previous_release=release["released_cap"]
            lead=release["lead"]
            assert lead==release_with_lead(cap,w["cycle"],6,mode=b["lead_mode"],applied=release["applied_before"],selected_preview=lead["selected_preview_l1"])
            if "decision_tick" in release:
                scan=next(c for c in w["native_scans"] if c["tick"]==release["decision_tick"])
                assert scan["pace_lead"]==lead and scan["predicted_l1"]==lead["selected_preview_l1"]
                assert any(e["tick"]==scan["tick"] and e["permitted"] and e["mass_permitted"] for e in w["energy"])
            for scan in w["native_scans"]:
                sp=scan["contact_specialization"]; rank=sp["allocation_ranking"]
                assert not rank["borrowed"]
                assert sp["fresh_positive_post"]<=sp["fresh_positive_full"]
                assert sp["fresh_post"]["union"]["predicted_l1"]<=sp["fresh_full"]["union"]["predicted_l1"]+MASS_TOL
                if constrained:
                    assert rank["ranking_basis"]=="post_only_fresh" and rank["support_share"]==0.
                    assert sp["effective_union_semantics"]=="post_only_ranking_before_budget"
                    i=rank["selected_index"]
                    if scan["selected"]=="fresh":
                        assert rank["selected_support_forecast_l1"]==0.
                        assert rank["selected_predicted_l1"]==scan["predicted_l1"]==min(sp["candidate_post_l1"][i],rank["forecast_allowance_l1"])
                        assert rank["selected_predicted_l1"]>0.
                    if i is None:
                        assert not any(x>0 for x in sp["candidate_post_l1"] if x is not None)
            assert release["applied_before"]==pytest.approx(cumulative,abs=1e-9)
            for c in w["native_captures"]:
                assert c["audit"]["changes_outside_cue"]==c["audit"]["consumed_without_transfer"]==0
                m=c["mass_receipt"]; actual=c["transfer"]["applied_transfer_l1"]
                assert m["before"]==pytest.approx(cumulative,abs=1e-9)
                cumulative+=actual
                assert m["cap"]==cap and 0<=m["factor"]<=m["native_factor"]
                assert actual==pytest.approx(m["predicted_l1"],abs=MASS_TOL) and cumulative<=m["released_cap"]+MASS_TOL
                assert m["released_cap"]==release["released_cap"]
                energy=next(e for e in w["energy"] if e["tick"]==c["tick"])
                assert energy["permitted"] and energy["mass_permitted"]
                if c["selected"]!="fresh":
                    assert "allocation" not in m
                    continue
                assert c["presentation_id"] in evidence
                alloc=m["allocation"]
                post,support=alloc["actual_post_l1"],alloc["actual_support_l1"]
                assert actual==pytest.approx(post+support,abs=MASS_TOL)
                assert post==pytest.approx(alloc["post_predicted_l1"],abs=MASS_TOL)
                assert support==pytest.approx(alloc["support_predicted_l1"],abs=MASS_TOL)
                assert support<=alloc["support_cap_l1"]+MASS_TOL
                assert support==0 or alloc["post_factor"]==m["native_factor"]
                assert len(alloc["actual_by_column"])==alloc["expected_columns"]
                if constrained:
                    assert c["contact_specialization"]["selected_policy"]=="specificity_post"
                    ledger=alloc["specificity"]
                    assert ledger["prior_post_l1"]==pytest.approx(post_total,abs=LEDGER_TOL)
                    assert ledger["prior_support_l1"]==pytest.approx(support_total,abs=LEDGER_TOL)
                    assert post>0 or support==0
                    assert support<=post/3+LEDGER_TOL
                    post_total+=post; support_total+=support
                    assert support_total<=post_total/3+LEDGER_TOL
                    assert ledger["post_after_l1"]==pytest.approx(post_total,abs=LEDGER_TOL)
                    assert ledger["support_after_l1"]==pytest.approx(support_total,abs=LEDGER_TOL)
                    assert ledger["support_fraction_after"]<=SUPPORT_FRACTION+LEDGER_TOL
                    assert alloc["support_cap_l1"]<=min(ledger["capture_support_cap_l1"],ledger["cumulative_support_cap_l1"],alloc["remaining_l1"]*.5)
                else:
                    assert "specificity" not in alloc
                    if mode.endswith("capacity"): assert support==0.
            assert cumulative==pytest.approx(w["cumulative_actual_l1"],abs=1e-9)
        assert cumulative==pytest.approx(b["applied_transfer_l1"],abs=1e-9) and cumulative<=cap+MASS_TOL
        assert previous_release==cap and b["capacity_debt"]==0
        if constrained:
            assert b["specificity_ledger"]["actual_post_l1"]==pytest.approx(post_total,abs=LEDGER_TOL)
            assert b["specificity_ledger"]["actual_support_l1"]==pytest.approx(support_total,abs=LEDGER_TOL)
            assert b["specificity_ledger"]["support_fraction"]<=SUPPORT_FRACTION+LEDGER_TOL
    # Same history at the first scan, post-only selection and lead must be
    # exactly strict's, irrespective of how much support could be captured.
    for prefix in ("paced_","matched_"):
        strict=branches[prefix+"post_capacity"]; specific=branches[prefix+"post_specificity"]
        s=next(c for w in strict["cycles"] for c in w["native_scans"])
        t=next(c for w in specific["cycles"] for c in w["native_scans"])
        assert s["tick"]==t["tick"] and s["selected"]==t["selected"]
        assert s["predicted_l1"]==t["predicted_l1"] and s.get("pace_lead")==t.get("pace_lead")
        assert s["contact_specialization"]["allocation_ranking"]["selected_index"]==t["contact_specialization"]["allocation_ranking"]["selected_index"]
    match=a["matched_mass_comparison"]
    assert match==matched_specificity_comparison(branches)
    assert len(match["cycles"])==6
    for r in match["cycles"]:
        assert (r["specificity_vs_strict_at_equal_total_mass"] is not None)==r["equal_positive_actual_mass"]
    result["fixture"]={"seeds":[29,30] if replication else [19,20],"train_families":sorted(families),
                       "train_cases":4,"protected_cases":6}
    directory=Path(os.environ.get("WAVE65_REPORT_DIR",str(tmp_path))); directory.mkdir(parents=True,exist_ok=True)
    label="replication" if replication else "primary"
    (directory/f"{label}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    def exact(panel): return {split:sum(r["status"]=="correct" for r in panel.values() if r["split"]==split) for split in ("train","protected")}
    print("WAVE65_"+label.upper()+" "+json.dumps({"physical_ticks":exp["total_physical_ticks"],
        "eval_ticks":result["eval_executed_ticks"],"capacity":{m:{k:v for k,v in c.items() if k not in ("last_contact_union","contact_union_l1_by_capture","max_fraction_of_union_by_capture")} for m,c in a["capacity"]["by_branch"].items()},
        "capacity_exact":{m:[exact(w["recall"]) for w in b["cycles"]] for m,b in branches.items()},
        "matched_mass_comparison":match},ensure_ascii=False))


def test_native_primary(tiny,tmp_path): _run(tiny,tmp_path,False)


def test_native_replication(tiny,tmp_path): _run(tiny,tmp_path,True)


def test_native_specificity_disjoint_writes_and_zero_post():
    from ziwago.scco.specificity_consolidation import plan_specificity_split,settle_specificity
    from ziwago.scco.contact_specialization import guarded_capture
    from ziwago.scco.replay_qualification import preview_capture
    from ziwago.config import USSynapseCfg
    from ziwago.core.synapse import GenesisSynapse
    for sign,sgn in (("exc",1.),("inh",-1.)):
        for post_active in (True,False):
            syn=GenesisSynapse(3,2,USSynapseCfg(density=1.,sign=sign))
            syn.w_slow.fill_(.3*sgn); syn.w_fast.fill_(.2*sgn); syn.tag.fill_(1.)
            cue=torch.ones(3)
            mask=torch.tensor([[post_active,False,False],[False,False,False]])
            before=syn.w_slow.clone(); tags=syn.tag.clone()
            post=lambda f:preview_capture(syn,cue,f,contact_mask=mask)[1]
            support=lambda f:preview_capture(syn,cue,f,contact_mask=~mask)[1]
            alloc=plan_specificity_split(post,support,.25,.2,prior_post=.1,prior_support=0.)
            assert (alloc["support_predicted_l1"]>0)==post_active
            p=guarded_capture(syn,cue,alloc["post_factor"],mask,.25)
            s=guarded_capture(syn,cue,alloc["support_factor"],~mask,.25)
            delta=(syn.w_slow-before).abs()
            pm,sm=p["applied_transfer_l1"],s["applied_transfer_l1"]
            assert float(delta[mask].sum())==pytest.approx(pm,abs=MASS_TOL)
            assert float(delta[~mask].sum())==pytest.approx(sm,abs=MASS_TOL)
            assert sm<=pm/3+LEDGER_TOL
            r=settle_specificity(alloc["specificity"],pm,sm,prior_post=.1,prior_support=0.)
            assert r["support_fraction_after"]<=SUPPORT_FRACTION+LEDGER_TOL
            if not post_active:
                assert torch.equal(before,syn.w_slow) and torch.equal(tags,syn.tag)


def test_equal_mass_gate_does_not_compare_unmatched_recall():
    recall={"a":{"split":"train","expected_onsets":[1],"status":"correct"}}
    def branch(masses):
        return {"start_sha256":"common","mass_cap":MATCHED_CAP,"cycles":[
            {"cycle":i,"natural_cycle":True,"ticks":8,"native_captures":[],
             "cumulative_actual_l1":mass,"recall":recall} for i,mass in enumerate(masses,1)]}
    r=matched_specificity_comparison({"matched_post_capacity":branch([0.,.04,.05]),
                                      "matched_post_specificity":branch([0.,.04,.06])})
    assert [w["equal_positive_actual_mass"] for w in r["cycles"]]==[False,True,False]
    assert r["cycles"][1]["specificity_vs_strict_at_equal_total_mass"] is not None
    assert r["final_quality_comparison"] is None and not r["final_equal_positive_actual_mass"]
