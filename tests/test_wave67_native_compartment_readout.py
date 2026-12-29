"""Independent physical Wave67 native compartment sensitivity and delayed retention contracts."""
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
    path=tmp_path/"wave67-anchor.pt"
    anchor=save_trace_anchor(tiny,path)
    initial=export_native_bundle(tiny)["export_sha256"]
    result=run_context_learning(tiny,corpus,keys,protected,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(protected),anchor_path=path,
        anchor_receipt=anchor,disposable=True,max_tokens=4,compare_compartment_readout=True,
        max_train_ticks=4096,max_eval_ticks=49152,max_seconds=1200.)
    assert export_native_bundle(tiny)["export_sha256"]==initial
    assert current_training_scope(tiny) is None and current_probe(tiny) is None and current_fresh_replay(tiny) is None
    assert result["schema"]=="ziwago.native_compartment_readout.v1"
    exp=result["arms"]["fixed"]["compartment_readout"]
    assert result["source_restored"] and exp["source_restored"]
    assert exp["protocol"]=="native_compartment_coupled_replay_readout"
    assert exp["contact_allocation"]=="post_priority_actual_fresh_fraction"
    assert not result["release_permitted"] and not exp["release_permitted"]
    assert exp["matched_retention_cycles"] and exp["total_physical_ticks"]==128+3*64+5*6*8+2*512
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
    from tools.probes.compartment_readout import ENDPOINTS,INTERVENTIONS,DELAY_TICKS,matched_delay
    from ziwago.organism.compartment_probe import current_compartment_probe
    assert current_compartment_probe() is None
    specific=branches["paced_post_specificity"]; strict=branches["paced_post_capacity"]
    assert "write_journal" not in strict and "delayed" not in strict
    assert not any("compartment_readout" in w for w in strict["cycles"])
    writes=specific["write_journal"]["writes"]; pairs=specific["compartment_writes"]
    assert writes and specific["applied_transfer_l1"]>0 and len(writes)==len(pairs)
    assert sum(r["actual_l1"] for r in writes)==pytest.approx(specific["applied_transfer_l1"],abs=MASS_TOL)
    for r,p in zip(writes,pairs,strict=True):
        assert all(p[k]==v for k,v in r.items())
        assert p["fast_moved_contacts"]<=p["moved_contacts"]
        origins=p["by_origin"]
        assert sum(v["contacts"] for v in origins.values())==r["moved_contacts"]
        assert sum(v["slow_l1"] for v in origins.values())==pytest.approx(r["actual_l1"],abs=MASS_TOL)
        assert sum(v["fast_l1"] for v in origins.values())==pytest.approx(p["fast_l1"],abs=MASS_TOL)
        assert sum(v["slow_signed"] for v in origins.values())==pytest.approx(p["slow_signed"],abs=MASS_TOL)
        assert sum(v["fast_signed"] for v in origins.values())==pytest.approx(p["fast_signed"],abs=MASS_TOL)
        assert all(p[k]>=0 for k in ("pair_residual_l1","native_sum_delta_l1","effective_delta_l1"))
    for w in specific["cycles"]:
        for c in w["native_captures"]:
            rows=[r for r in writes if r["tick"]==c["tick"]]
            assert rows and sum(r["moved_contacts"] for r in rows)==c["transfer"]["matching_synapses"]
            assert sum(r["actual_l1"] for r in rows)==pytest.approx(c["transfer"]["applied_transfer_l1"],abs=MASS_TOL)
        if w["cycle"] not in ENDPOINTS:
            assert "compartment_readout" not in w
            continue
        d=w["compartment_readout"]
        assert d["endpoint"]==w["cycle"]
        _verify_endpoint(d,w["recall"],w["cumulative_actual_l1"])
        assert d["journal"]["all_reversible_contacts"]>0
        j=d["journal"]
        observed=[p for p in pairs if p["tick"]<=d["physical_tick"]]
        for field in ("fast_write_l1","pair_residual_l1","native_sum_delta_l1","effective_delta_l1"):
            source="fast_l1" if field=="fast_write_l1" else field
            assert j["cumulative_"+field]==pytest.approx(sum(p[source] for p in observed),abs=MASS_TOL)
        if w["cycle"]==6:assert j==specific["write_journal"]["endpoint"]
    awake=a["learning_arms"][AGREEMENT_ARMS[0]]["awake_hold"]
    assert all("delayed" not in b["awake_hold"] for n,b in a["learning_arms"].items() if n!=AGREEMENT_ARMS[0])
    for name,b in (("awake",awake),("specific",specific)):
        d=b["delayed"]
        assert d["wait"]["ticks"]==DELAY_TICKS and sum(d["wait"]["phase_ticks"].values())==DELAY_TICKS
        assert d["wait"]["replay_attempts"]==0 and d["reservoir_after"]["tick"]-d["reservoir_before"]["tick"]==DELAY_TICKS
        assert d["fast_l1_delta"]==pytest.approx(d["reservoir_after"]["fast_l1"]-d["reservoir_before"]["fast_l1"])
        assert d["status"]==("MATCHABLE_AWAKE_DELAY" if d["wait"]["awake_control_valid"] else "INCONCLUSIVE_PHASE_TRANSITION")
        assert (d["recall"] is not None)==(d["wait"]["end_phase"]=="awake")
        if name=="specific" and d["recall"] is not None:
            _verify_endpoint(d["compartment_readout"],d["recall"],b["applied_transfer_l1"])
            assert d["compartment_readout"]["endpoint"]=="delayed"
        else:assert d["compartment_readout"] is None
    assert a["matched_delay"]==matched_delay(awake,specific)
    assert (a["matched_delay"]["strict_comparison"] is not None)==a["matched_delay"]["matched_awake_delay"]
    result["fixture"]={"seeds":[29,30] if replication else [19,20],"train_families":sorted(families),
                      "train_cases":4,"protected_cases":6}
    directory=Path(os.environ.get("WAVE67_REPORT_DIR",str(tmp_path))); directory.mkdir(parents=True,exist_ok=True)
    label="replication" if replication else "primary"
    (directory/f"{label}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("WAVE67_"+label.upper()+" "+json.dumps({"physical_ticks":exp["total_physical_ticks"],
        "eval_ticks":result["eval_executed_ticks"],"matched_delay":a["matched_delay"],
        "endpoints":[{"endpoint":d["endpoint"],"paired_contacts":d["journal"]["paired_certified_contacts"],
                      "slow_contacts":d["journal"]["all_reversible_contacts"],
                      "fast_contacts":d["journal"]["fast_nonzero_net"],
                      "variants":{n:{"intervention":v["intervention"],"drive":v["drive_comparison"]["counts"],
                                "margin":v["margin_comparison"]["counts"],"readout":v["readout_comparison"]["counts"]}
                                  for n,v in d["variants"].items()}}
                     for d in [*[w["compartment_readout"] for w in specific["cycles"] if "compartment_readout" in w],
                               specific["delayed"]["compartment_readout"]] if d is not None]},ensure_ascii=False))


def _verify_endpoint(d,intact,applied):
    from tools.probes.compartment_readout import INTERVENTIONS
    j=d["journal"]
    assert d["source_restored"] and not d["release_permitted"] and d["intact_repeat_matched"]
    assert d["status"]=="PAIRED_NATIVE_DIAGNOSTIC_ONLY"
    assert j["actual_native_l1"]==pytest.approx(applied,abs=MASS_TOL)
    assert j["touched"]==j["discontinuous"]+j["endpoint_mismatch"]+j["certified"]
    assert j["touched"]==j["fast_discontinuous"]+j["fast_endpoint_mismatch"]+j["fast_certified"]
    assert j["fast_certified"]==j["fast_nonzero_net"]+j["fast_certified_zero_net"]
    assert j["paired_certified_contacts"]<=min(j["all_reversible_contacts"],j["fast_nonzero_net"])
    assert set(d["variants"])==set(INTERVENTIONS) and d["variants"]["intact_repeat"]["panel"]==intact
    total_expected=total_matched=0
    for r in intact.values():
        c=r["wave67_drive"]["counts"]
        assert c.get("expected_rows",0)==c.get("matched_rows",0)+c.get("ambiguous_rows",0)+c.get("missing_rows",0)
        total_expected+=c.get("expected_rows",0);total_matched+=c.get("matched_rows",0)
        for pos in r["wave67_drive"]["positions"]:
            for row in pos["rows"]:
                assert row["nonzero_terms"]<=row["open_contact_samples"]<=row["pre_active_contact_samples"]
                assert sum(x["contacts"] for x in row["by_origin"])==row["tracked_contacts"]
                assert sum(x["nonzero_terms"] for x in row["by_origin"])==row["nonzero_terms"]
        for m in r["wave67_margin"]:
            if m["available"]:
                assert m["margin"]==pytest.approx(m["target_logit"]-m["competitor_logit"])
    assert total_expected>0 and total_matched>0
    for name,mode in INTERVENTIONS.items():
        v=d["variants"][name];e=v["intervention"]
        assert e["mode"]==mode and e["physical_tick"]==d["physical_tick"] and set(v["panel"])==set(intact)
        count=0 if mode=="intact" else j["all_reversible_contacts"] if mode=="all_slow" else j["fast_nonzero_net"] if mode=="all_fast" else j["paired_certified_contacts"]
        assert e["contacts"]==count
        s=j["all_reversible_net_l1"] if mode=="all_slow" else j["paired_slow_net_l1"] if mode in ("paired_slow","paired_both") else 0.
        f=j["all_fast_net_l1"] if mode=="all_fast" else j["paired_fast_net_l1"] if mode in ("paired_fast","paired_both") else 0.
        assert e["slow_undo_l1"]==pytest.approx(s,abs=MASS_TOL) and e["fast_undo_l1"]==pytest.approx(f,abs=MASS_TOL)
        c=v["margin_comparison"]["counts"]
        assert c.get("comparable",0)+c.get("unavailable",0)==c["common_prefixes"]
        c=v["drive_comparison"]["counts"]
        assert c.get("effective_comparable",0)+c.get("effective_unavailable",0)==c.get("matched_drive_rows",0)
        assert c.get("ff_drive_comparable",0)==c.get("matched_drive_rows",0)
        if not count:assert v["panel"]==intact


def test_native_primary(tiny,tmp_path): _run(tiny,tmp_path,False)


def test_native_replication(tiny,tmp_path): _run(tiny,tmp_path,True)


@pytest.mark.parametrize("sign,sgn",[("exc",1.),("inh",-1.)])
def test_native_compartment_transfer_and_certification(sign,sgn):
    from types import SimpleNamespace
    from ziwago.config import USSynapseCfg
    from ziwago.core.synapse import GenesisSynapse
    from ziwago.scco.replay_qualification import qualified_capture
    from ziwago.scco.compartment_journal import CompartmentReplayJournal
    syn=GenesisSynapse(3,2,USSynapseCfg(density=1.,sign=sign))
    syn.w_slow.fill_(.3*sgn);syn.w_fast.fill_(.2*sgn);syn.tag.fill_(1.)
    core=SimpleNamespace(moe_cortex=SimpleNamespace(columns=[SimpleNamespace(w_ff=syn)]),
                         chemistry=SimpleNamespace(tick=1,is_awake=True),_evaluation_depth=0)
    j=CompartmentReplayJournal(core,max_cells=6)
    initial_s=syn.w_slow.clone();initial_f=syn.w_fast.clone()
    cue=torch.ones(3)
    post=torch.tensor([[True,False,False],[False,False,False]])
    mask=torch.tensor([[True,False,True],[False,False,False]])
    def cap(mask,cohort,partition,pid):
        def fn(s,c,f,return_stats=True):return qualified_capture(s,c,f,return_stats=return_stats,contact_mask=mask)
        return j.capture(0,syn,cue,.25,fn,cohort=cohort,post_mask=partition,tick=core.chemistry.tick,presentation_id=pid)
    cap(mask,"fresh",post,"lesson-1")
    r=j.endpoint();p=j.pair_writes[0]
    assert r["paired_certified_contacts"]==2 and r["fast_certified"]==2
    assert p["by_origin"]["fresh_post"]["contacts"]==p["by_origin"]["fresh_support"]["contacts"]==1
    assert p["fast_l1"]==pytest.approx(p["actual_l1"],abs=MASS_TOL)
    assert p["pair_residual_l1"]<=MASS_TOL and p["effective_delta_l1"]<=MASS_TOL
    slow=syn.w_slow.clone();fast=syn.w_fast.clone();tag=syn.tag.clone()
    for mode in ("paired_slow","paired_fast","paired_both"):
        with j.intervene_compartments(mode) as e:
            assert e["contacts"]==2
            assert torch.equal(syn.w_slow,initial_s if mode!="paired_fast" else slow)
            assert torch.equal(syn.w_fast,initial_f if mode!="paired_slow" else fast)
            assert torch.equal(syn.tag,tag)
            if mode=="paired_both":assert e["sum_undo_l1"]<=MASS_TOL and e["effective_undo_l1"]<=MASS_TOL
            else:assert e["sum_undo_l1"]>0
        assert torch.equal(syn.w_slow,slow) and torch.equal(syn.w_fast,fast) and j.endpoint()==r
    # Change one contact's fast state between real captures; its slow history
    # is still reliable, but paired provenance is no longer certified there.
    syn.w_fast[0,2]+=.01*sgn
    syn.tag.fill_(1.);core.chemistry.tick+=1
    cap(mask,"carried",None,None)
    r=j.endpoint()
    assert r["mixed_origin_contacts"]==2 and r["fast_discontinuous"]==1
    assert r["paired_certified_contacts"]==1 and r["all_reversible_contacts"]==2
    syn.w_fast[0,0]+=.01*sgn
    r=j.endpoint();assert r["fast_endpoint_mismatch"]==1 and r["paired_certified_contacts"]==0
    assert r["all_reversible_contacts"]==2


def test_native_drive_observer_cold_silence_and_active_projection():
    from types import SimpleNamespace
    from ziwago.config import USSynapseCfg
    from ziwago.core.synapse import GenesisSynapse
    from ziwago.scco.replay_qualification import qualified_capture
    from ziwago.scco.compartment_journal import CompartmentReplayJournal
    from ziwago.organism.compartment_probe import compartment_probe,observe_ff_drive,current_compartment_probe
    syn=GenesisSynapse(3,2,USSynapseCfg(density=1.,sign="exc"))
    syn.enable_block_sparse=True
    syn.w_slow.fill_(.3);syn.w_fast.fill_(.2);syn.tag.fill_(1.)
    core=SimpleNamespace(moe_cortex=SimpleNamespace(columns=[SimpleNamespace(w_ff=syn)]),
                         chemistry=SimpleNamespace(tick=1,is_awake=True),_evaluation_depth=0)
    journal=CompartmentReplayJournal(core)
    journal.capture(0,syn,torch.ones(3),.25,qualified_capture,cohort="carried",post_mask=None,tick=1,presentation_id=None)
    core._evaluation_depth=1;core.learning_enabled=False;core.life=SimpleNamespace(learning_enabled=False)
    with compartment_probe(core,journal) as scope:
        for x in (torch.zeros(3),torch.tensor([1.,0.,1.])):
            drive,gate=syn.drive(x,return_transmission_gate=True)
            observe_ff_drive(syn,x,gate,drive,drive.clamp_min(0.))
        silent,active=scope.rows
        assert not silent["effective"]["available"] and silent["nonzero_terms"]==0
        assert active["effective"]["available"] and active["open_contact_samples"]==4 and active["nonzero_terms"]==4
        assert active["native_ff_drive_l1"]==pytest.approx(active["projected_subset_row_l1"],abs=MASS_TOL)
    assert current_compartment_probe() is None
