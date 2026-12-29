"""Independent physical Wave69 threshold-resolved native FF recall contracts."""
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
    path=tmp_path/"wave69-anchor.pt"
    anchor=save_trace_anchor(tiny,path)
    initial=export_native_bundle(tiny)["export_sha256"]
    result=run_context_learning(tiny,corpus,keys,protected,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(protected),anchor_path=path,
        anchor_receipt=anchor,disposable=True,max_tokens=4,compare_threshold_recall=True,
        max_train_ticks=8192,max_eval_ticks=49152,max_seconds=1500.)
    assert export_native_bundle(tiny)["export_sha256"]==initial
    assert current_training_scope(tiny) is None and current_probe(tiny) is None and current_fresh_replay(tiny) is None
    assert result["schema"]=="ziwago.native_threshold_recall.v1"
    exp=result["arms"]["fixed"]["threshold_recall"]
    assert result["source_restored"] and exp["source_restored"]
    assert exp["protocol"]=="native_threshold_resolved_afferent_recall"
    assert exp["contact_allocation"]=="post_priority_actual_fresh_fraction"
    assert not result["release_permitted"] and not exp["release_permitted"]
    assert exp["matched_retention_cycles"] and exp["total_physical_ticks"]==128+3*64+5*6*8+6*512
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
    from tools.probes.autonomous_aging import matched_aging
    from ziwago.organism.retention_aging import current_aging_scope
    assert current_aging_scope() is None
    specific=branches["paced_post_specificity"]
    strict=branches["paced_post_capacity"]
    assert "write_journal" not in strict and "aging_factorial" not in strict
    assert specific["write_journal"]["writes"] and specific["applied_transfer_l1"]>0
    assert sum(w["actual_l1"] for w in specific["write_journal"]["writes"])==pytest.approx(
        specific["applied_transfer_l1"],abs=MASS_TOL)
    awake=a["learning_arms"][AGREEMENT_ARMS[0]]["awake_hold"]
    assert all("aging_factorial" not in b["awake_hold"] for n,b in a["learning_arms"].items() if n!=AGREEMENT_ARMS[0])
    for name,b in (("awake",awake),("specific",specific)):
        f=b["aging_factorial"]
        assert f["source_restored"] and not f["release_permitted"]
        expected={"stock_intact","autonomous_ff_intact"}
        if name=="specific":
            expected|={"stock_pair_reversed","autonomous_ff_pair_reversed"}
            assert f["certificate"]==specific["write_journal"]["endpoint"]
            assert f["paired_contacts"]==f["certificate"]["paired_certified_contacts"]>0
        else:
            assert f["paired_contacts"]==0 and not f["paired_mass"]
        assert set(f["arms"])==expected and len({d["start_sha256"] for d in f["arms"].values()})==1
        for arm,d in f["arms"].items():
            c=d["clock"]; w=d["wait"]
            assert w["ticks"]==512 and w["replay_attempts"]==0 and sum(w["phase_ticks"].values())==512
            assert c["calls"]==c["expected_calls"]==512*len(tiny.moe_cortex.columns)
            assert c["end_tick"]-c["start_tick"]==512
            assert d["reservoir_after"]["tick"]-d["reservoir_before"]["tick"]==512
            assert c["tags_unchanged"] and c["eligibility_unchanged"] and not c["protected_change_count"]
            for cid in range(len(tiny.moe_cortex.columns)):
                rows=[r for r in c["rows"] if r["column_id"]==cid]
                assert [r["tick"] for r in rows]==list(range(c["start_tick"]+1,c["end_tick"]+1))
                assert all(r["fast_rate"]==.9995 and r["protected_change_count"]==0 for r in rows)
            if arm.startswith("stock"):
                assert c["authorized_calls"]==c["actual_decay_calls"]==c["fast_delta_l1"]==c["slow_delta_l1"]==0
                if w["awake_control_valid"]:
                    assert d["reservoir_before"]["by_column"]==d["reservoir_after"]["by_column"]
            else:
                assert c["authorized_calls"]==w["phase_ticks"].get("awake",0)*len(tiny.moe_cortex.columns)
                assert c["actual_decay_calls"]<=c["authorized_calls"]
                if w["awake_control_valid"]:
                    assert c["actual_decay_calls"]==c["expected_calls"] and c["fast_delta_l1"]>0
                    assert d["fast_l1_delta"]<0
            assert (d["recall"] is not None)==(w["end_phase"]=="awake")
        assert f["matched_awake"]==all(c["matched_awake"] for c in f["comparisons"].values())
        for c in f["comparisons"].values():
            assert (c["retention"] is not None)==c["matched_awake"]
        if name=="specific":
            m=f["paired_mass"]
            assert m["stock"]["before"]==m["autonomous_ff"]["before"]
            assert m["stock"]["before"]["slow"]["difference_l1"]>0
            assert m["stock"]["before"]["fast"]["difference_l1"]>0
            if f["matched_awake"]:
                assert m["stock"]["before"]["sum"]==m["stock"]["after"]["sum"]
                # Physical dose, not a required increase in exact recall or margin.
                assert m["autonomous_ff"]["after"]["sum"]["difference_l1"]>m["stock"]["after"]["sum"]["difference_l1"]
                assert f["mass_interaction"] is not None
            else:
                assert f["mass_interaction"] is None
    assert a["matched_aging"]==matched_aging(awake,specific)
    from ziwago.organism.threshold_recall import current_threshold_scope,compare_threshold,MODES,MAX_GAIN
    assert current_threshold_scope() is None
    for name,b in (("awake",awake),("specific",specific)):
        f=b["aging_factorial"]
        comparisons=f["threshold_comparisons"]
        for arm,d in f["arms"].items():
            if not d["wait"]["awake_control_valid"]:
                continue
            assert set(d["gain_reads"])==(set(MODES[1:]) if arm.startswith("autonomous_ff") else set())
            for mode,panel in {"observe":d["recall"],**d["gain_reads"]}.items():
                assert set(panel)==set(d["recall"])
                dose=rows=0
                for r in panel.values():
                    t=r["wave69_threshold"]
                    dose+=t["all_execution_dose"]["added_l1"]
                    rows+=t["counts"].get("matched",0)
                    assert t["counts"]["observed"]>0
                    for p in t["positions"]:
                        for q in p["rows"]:
                            assert q["mode"]==mode
                            assert 0<=q["added_l1"]<=q["stock_l1"]*MAX_GAIN+1e-4
                            assert all(s==(u and o and not m) for s,u,o,m in zip(q["spikes"],q["supra"],q["refr_open"],q["down"],strict=True))
                            assert all((x>y)==supra for x,y,supra in zip(q["v_s"],q["theta"],q["supra"],strict=True))
                            assert all(0<=g<=MAX_GAIN+1e-7 for g in q["gain_fraction"])
                            assert all(g==0 or e for g,e in zip(q["gain_fraction"],q["eligible"],strict=True))
                            if mode=="proximal_15":
                                assert all(g==0 or p for g,p in zip(q["gain_fraction"],q["proximal"],strict=True))
                assert rows>0
                if mode=="observe":assert dose==0
                if mode=="uniform_15":assert dose>0
                # A nonzero proximal dose is not required: absence of eligible
                # near-threshold cells is a legitimate negative finding.
                if mode!="observe":
                    assert comparisons[arm+"_"+mode]["threshold"]==compare_threshold(d["recall"],panel)
        if name=="specific" and f["matched_awake"]:
            assert f["arms"]["autonomous_ff_intact"]["observer_repeat"] is True
            assert {"stock_pair_observe","autonomous_ff_pair_observe","autonomous_ff_pair_proximal_15","autonomous_ff_pair_uniform_15"}<=set(comparisons)
            for mode in MODES:
                r,i=f["arms"]["autonomous_ff_pair_reversed"],f["arms"]["autonomous_ff_intact"]
                x,y=(r["recall"],i["recall"]) if mode=="observe" else (r["gain_reads"][mode],i["gain_reads"][mode])
                assert comparisons["autonomous_ff_pair_"+mode]["threshold"]==compare_threshold(x,y)
                assert comparisons["autonomous_ff_pair_"+mode]["threshold"]["counts"]["matched_rows"]>0
    result["fixture"]={"seeds":[29,30] if replication else [19,20],"train_families":sorted(families),
                      "train_cases":4,"protected_cases":6}
    directory=Path(os.environ.get("WAVE69_REPORT_DIR",str(tmp_path))); directory.mkdir(parents=True,exist_ok=True)
    label="replication" if replication else "primary"
    (directory/f"{label}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("WAVE69_"+label.upper()+" "+json.dumps({"physical_ticks":exp["total_physical_ticks"],
        "eval_ticks":result["eval_executed_ticks"],
        "threshold_comparisons":{n:{k:{"threshold":v["threshold"]["counts"],"readout":v["readout"]["counts"],
                      "margin":v["margin"]["counts"],"retention":v["retention"]}
               for k,v in b["aging_factorial"]["threshold_comparisons"].items()}
               for n,b in (("awake",awake),("specific",specific))}},ensure_ascii=False))


def test_native_primary(tiny,tmp_path): _run(tiny,tmp_path,False)


def test_native_replication(tiny,tmp_path): _run(tiny,tmp_path,True)


@pytest.mark.parametrize("mode",["observe","proximal_15","uniform_15"])
def test_native_threshold_seam(mode):
    from types import SimpleNamespace as NS
    from ziwago.config import USNeuronCfg
    from ziwago.core.neuron import USNeuronPool
    from ziwago.organism.threshold_recall import threshold_scope,start_ff,record_basal,current_threshold_scope,MAX_GAIN
    p=USNeuronPool(5,USNeuronCfg())
    p.reset_state(1)
    p.v_s.copy_(p.theta-torch.tensor([[1.,4.,10.,1.,1.]]))
    p.refr[0,3]=2.
    p.energy[0,4]=.4
    direct=torch.tensor([[1.,0.,1.,1.,1.]])
    col=NS(pyr=p)
    core=NS(_evaluation_depth=1,learning_enabled=False,life=NS(learning_enabled=False),
            chemistry=NS(tick=1,phase="awake",is_awake=True),moe_cortex=NS(columns=[col]))
    before=direct.clone()
    assert start_ff(col,direct,exclusive=False) is direct
    with threshold_scope(core,mode) as scope:
        applied=start_ff(col,direct,exclusive=True)
        zeros=torch.zeros_like(applied)
        record_basal(col,applied,zeros,zeros)
        out=p.step(applied,zeros,zeros)
        assert len(scope.rows)==1
    assert current_threshold_scope() is None and torch.equal(direct,before)
    r=scope.rows[0]
    assert r["spikes"]==out.s.bool().reshape(-1).tolist()
    assert r["theta"]==out.theta_eff.reshape(-1).tolist()
    assert r["applied_direct"][1]==0. and r["applied_direct"][3:]==[1.,1.]
    if mode=="observe":assert applied is direct and r["added_l1"]==0
    elif mode=="proximal_15":assert 1<r["applied_direct"][0]<1+MAX_GAIN and r["applied_direct"][2]==1
    else:assert r["applied_direct"][0]==pytest.approx(1+MAX_GAIN) and r["applied_direct"][2]==pytest.approx(1+MAX_GAIN)
    core.learning_enabled=True
    with pytest.raises(RuntimeError,match="read-only"):
        with threshold_scope(core,mode):pass
