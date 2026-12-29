"""Independent physical Wave66 native endpoint interventions and provenance contracts."""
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
from tools.probes.residual_learning import READOUT_CAPACITY,AGREEMENT_ARMS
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
    path=tmp_path/"wave66-anchor.pt"
    anchor=save_trace_anchor(tiny,path)
    initial=export_native_bundle(tiny)["export_sha256"]
    result=run_context_learning(tiny,corpus,keys,protected,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(protected),anchor_path=path,
        anchor_receipt=anchor,disposable=True,max_tokens=4,compare_readout_coupling=True,
        max_train_ticks=4096,max_eval_ticks=32768,max_seconds=1200.)
    assert export_native_bundle(tiny)["export_sha256"]==initial
    assert current_training_scope(tiny) is None and current_probe(tiny) is None and current_fresh_replay(tiny) is None
    assert result["schema"]=="ziwago.native_replay_readout_coupling.v1"
    exp=result["arms"]["fixed"]["readout_coupling"]
    assert result["source_restored"] and exp["source_restored"]
    assert exp["protocol"]=="native_replay_readout_causal_localization"
    assert exp["contact_allocation"]=="post_priority_actual_fresh_fraction"
    assert not result["release_permitted"] and not exp["release_permitted"]
    assert exp["matched_retention_cycles"] and exp["total_physical_ticks"]==128+3*64+5*6*8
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
    assert set(branches)==set(READOUT_CAPACITY)
    assert len({b["start_sha256"] for b in branches.values()})==1
    for mode,b in branches.items():
        cap=MASS_CAP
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
    from tools.probes.replay_readout import ENDPOINTS,INTERVENTIONS
    specific=branches["paced_post_specificity"]
    strict=branches["paced_post_capacity"]
    assert "write_journal" not in strict and all("readout_coupling" not in w for w in strict["cycles"])
    s=next(c for w in strict["cycles"] for c in w["native_scans"])
    t=next(c for w in specific["cycles"] for c in w["native_scans"])
    assert (s["tick"],s["selected"],s["predicted_l1"],s.get("pace_lead"))==(t["tick"],t["selected"],t["predicted_l1"],t.get("pace_lead"))
    writes=specific["write_journal"]["writes"]
    assert writes and specific["applied_transfer_l1"]>0
    assert sum(r["actual_l1"] for r in writes)==pytest.approx(specific["applied_transfer_l1"],abs=MASS_TOL)
    for w in specific["cycles"]:
        for c in w["native_captures"]:
            rows=[r for r in writes if r["tick"]==c["tick"]]
            assert rows and len({r["column_id"] for r in rows})==len(rows)
            assert all(r["cohort"]==c["selected"] and r["presentation_id"]==c["presentation_id"] for r in rows)
            assert sum(r["actual_l1"] for r in rows)==pytest.approx(c["transfer"]["applied_transfer_l1"],abs=MASS_TOL)
            assert sum(r["moved_contacts"] for r in rows)==c["transfer"]["matching_synapses"]
            for r in rows:
                assert r["moved_contacts"]>=0 and r["actual_l1"]>=0
                assert r["post_contacts"]+r["support_contacts"]==(r["moved_contacts"] if r["cohort"]=="fresh" else 0)
                assert all(len(r[x])==64 for x in ("indices_sha256","before_sha256","after_sha256"))
        if w["cycle"] not in ENDPOINTS:
            assert "readout_coupling" not in w
            continue
        d=w["readout_coupling"]; j=d["journal"]
        assert d["source_restored"] and not d["release_permitted"]
        assert d["intact_repeat_matched"] and d["status"]=="PAIRED_NATIVE_DIAGNOSTIC_ONLY"
        assert set(d["variants"])==set(INTERVENTIONS) and d["variants"]["intact_repeat"]["panel"]==w["recall"]
        assert j["touched"]==j["discontinuous"]+j["endpoint_mismatch"]+j["certified"]
        assert j["certified"]==j["certified_zero_net"]+j["all_reversible_contacts"]
        assert j["exclusive_fresh_post_contacts"]<=j["all_reversible_contacts"]
        assert j["exclusive_fresh_post_net_l1"]<=j["all_reversible_net_l1"]+MASS_TOL
        assert j["actual_native_l1"]==pytest.approx(w["cumulative_actual_l1"],abs=MASS_TOL)
        assert j["physical_tick"]==d["physical_tick"]
        assert j["capture_column_calls"]==sum(r["tick"]<=d["physical_tick"] for r in writes)
        for arm,(mode,cues_off) in INTERVENTIONS.items():
            v=d["variants"][arm]; e=v["intervention"]
            assert v["token_cues_off"]==cues_off and e["physical_tick"]==d["physical_tick"]
            assert e["mode"]==mode and set(v["panel"])==set(w["recall"])
            expected=("all_reversible" if mode=="all_replay_slow" else "exclusive_fresh_post")
            assert e["contacts"]==(0 if mode=="intact" else j[expected+"_contacts"])
            assert e["undo_net_l1"]==pytest.approx(0. if mode=="intact" else j[expected+"_net_l1"],abs=MASS_TOL)
            counts=v["comparison"]["counts"]
            assert counts["cases"]==len(w["recall"])==10
            for field in ("context","mesh_input","physical","event","readout_features","raw_score","argmax","committed_decision"):
                assert counts.get(field+"_comparable",0)+counts.get(field+"_unavailable",0)==counts["common_prefixes"]
                assert counts.get(field+"_different",0)<=counts.get(field+"_comparable",0)
        if w["cycle"]==6:
            assert j==specific["write_journal"]["endpoint"]
    result["fixture"]={"seeds":[29,30] if replication else [19,20],"train_families":sorted(families),
                       "train_cases":4,"protected_cases":6}
    directory=Path(os.environ.get("WAVE66_REPORT_DIR",str(tmp_path))); directory.mkdir(parents=True,exist_ok=True)
    label="replication" if replication else "primary"
    (directory/f"{label}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("WAVE66_"+label.upper()+" "+json.dumps({"physical_ticks":exp["total_physical_ticks"],
        "eval_ticks":result["eval_executed_ticks"],
        "endpoints":[{"cycle":w["cycle"],"journal":w["readout_coupling"]["journal"],
            "faults":w["readout_coupling"]["intact_faults"],
            "variants":{k:v["comparison"]["counts"] for k,v in w["readout_coupling"]["variants"].items()}}
            for w in specific["cycles"] if "readout_coupling" in w]},ensure_ascii=False))


def test_native_primary(tiny,tmp_path): _run(tiny,tmp_path,False)


def test_native_replication(tiny,tmp_path): _run(tiny,tmp_path,True)


@pytest.mark.parametrize("sign,sgn",[("exc",1.),("inh",-1.)])
def test_native_endpoint_journal_origin_and_drift(sign,sgn):
    from types import SimpleNamespace
    from ziwago.config import USSynapseCfg
    from ziwago.core.synapse import GenesisSynapse
    from ziwago.scco.replay_qualification import qualified_capture
    from ziwago.scco.replay_write_journal import ReplayWriteJournal
    syn=GenesisSynapse(3,2,USSynapseCfg(density=1.,sign=sign))
    syn.w_slow.fill_(.3*sgn); syn.w_fast.fill_(.2*sgn); syn.tag.fill_(1.)
    core=SimpleNamespace(moe_cortex=SimpleNamespace(columns=[SimpleNamespace(w_ff=syn)]),
                         chemistry=SimpleNamespace(tick=1,is_awake=True),_evaluation_depth=0)
    journal=ReplayWriteJournal(core,max_cells=6)
    initial=syn.w_slow.clone()
    post=torch.tensor([[True,False,True],[False,False,False]])
    carried=torch.tensor([[False,False,True],[False,False,True]])
    cue=torch.ones(3)
    def capture(mask,cohort,partition,pid):
        def fn(s,c,f,return_stats=True):
            return qualified_capture(s,c,f,return_stats=return_stats,contact_mask=mask)
        return journal.capture(0,syn,cue,.25,fn,cohort=cohort,post_mask=partition,
                               tick=core.chemistry.tick,presentation_id=pid)
    a=capture(post,"fresh",post,"lesson-1")
    assert a["matching_synapses"]==2
    core.chemistry.tick+=1
    syn.w_fast.fill_(.2*sgn); syn.tag.fill_(1.)
    b=capture(carried,"carried",None,None)
    assert b["matching_synapses"]==2
    syn.w_slow[1,2]+=.01*sgn
    current=syn.w_slow.clone(); fast=syn.w_fast.clone(); tag=syn.tag.clone()
    j=journal.endpoint()
    assert j["touched"]==3 and j["endpoint_mismatch"]==1 and j["discontinuous"]==0
    assert j["all_reversible_contacts"]==2 and j["exclusive_fresh_post_contacts"]==1
    with journal.intervene("fresh_post_slow") as receipt:
        assert receipt["contacts"]==1 and syn.w_slow[0,0]==initial[0,0] and syn.w_slow[0,2]==current[0,2]
        assert torch.equal(syn.w_fast,fast) and torch.equal(syn.tag,tag)
    assert torch.equal(syn.w_slow,current) and journal.endpoint()==j
    with journal.intervene("all_replay_slow") as receipt:
        assert receipt["contacts"]==2 and torch.equal(syn.w_slow[post],initial[post])
        assert syn.w_slow[1,2]==current[1,2] and torch.equal(syn.w_fast,fast) and torch.equal(syn.tag,tag)
    assert torch.equal(syn.w_slow,current)
    core.chemistry.tick+=1
    syn.w_fast.fill_(.2*sgn); syn.tag.fill_(1.)
    capture(carried,"carried",None,None)
    assert journal.endpoint()["discontinuous"]==1
    with pytest.raises(RuntimeError,match="cell budget"):
        ReplayWriteJournal(core,max_cells=5).capture(0,syn,cue,.25,qualified_capture,
            cohort="carried",post_mask=None,tick=core.chemistry.tick,presentation_id=None)
