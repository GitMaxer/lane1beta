"""Independent physical Wave72 coverage-preserving sparse replay contracts."""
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
from tools.probes.residual_learning import COVERAGE_CAPACITY,AGREEMENT_ARMS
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
    path=tmp_path/"wave72-anchor.pt"
    anchor=save_trace_anchor(tiny,path)
    initial=export_native_bundle(tiny)["export_sha256"]
    result=run_context_learning(tiny,corpus,keys,protected,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(protected),anchor_path=path,
        anchor_receipt=anchor,disposable=True,max_tokens=4,compare_coverage_concentration=True,
        max_train_ticks=8192,max_eval_ticks=49152,max_seconds=1800.)
    assert export_native_bundle(tiny)["export_sha256"]==initial
    assert current_training_scope(tiny) is None and current_probe(tiny) is None and current_fresh_replay(tiny) is None
    assert result["schema"]=="ziwago.native_coverage_concentration.v1"
    exp=result["arms"]["fixed"]["coverage_concentration"]
    assert result["source_restored"] and exp["source_restored"]
    assert exp["protocol"]=="native_post_row_coverage_consolidation"
    assert exp["contact_allocation"]=="post_priority_actual_fresh_fraction"
    assert not result["release_permitted"] and not exp["release_permitted"]
    assert exp["matched_retention_cycles"]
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
    assert set(branches)==set(COVERAGE_CAPACITY)
    assert len({b["start_sha256"] for b in branches.values()})==1
    for mode,b in branches.items():
        assert b["applied_transfer_l1"]<=MASS_CAP+MASS_TOL
        assert b["mass_cap"]==MASS_CAP
        for w in b["cycles"]:
            assert w["natural_cycle"] and w["ticks"]==8 and w["recall"] is not None
            assert w["cumulative_actual_l1"]<=w["release"]["released_cap"]+MASS_TOL
            assert w["queue_provenance"]["removal_reconciled_with_attempts"]
            for c in w["native_captures"]:
                assert c["audit"]["changes_outside_cue"]==c["audit"]["consumed_without_transfer"]==0
                m=c["mass_receipt"]
                assert 0<=m["factor"]<=m["native_factor"] and m["after"]<=m["released_cap"]+MASS_TOL
                assert c["transfer"]["applied_transfer_l1"]==pytest.approx(m["predicted_l1"],abs=MASS_TOL)
                if c["selected"]=="fresh" and mode in ("paced_post_leverage","paced_post_coverage"):
                    a0=m["allocation"]; focus=a0["concentration"]
                    assert a0["actual_post_l1"]<=focus["target_post_l1"]+MASS_TOL
                    assert focus["planned_nonzero_contacts"]<=focus["baseline_contacts"]
                    assert a0["specificity"]["support_fraction_after"]<=SUPPORT_FRACTION+LEDGER_TOL
                    if mode=="paced_post_coverage":
                        cv=focus["coverage"]
                        assert cv is not None
                        assert cv["all_baseline_rows_preserved"] and cv["outside_baseline_rows"]==0
                        assert cv["retained_baseline_rows"]==cv["baseline"]["row_count"]==cv["actual"]["row_count"]
                        assert cv["actual"]["contacts"]==focus["planned_nonzero_contacts"]
                        assert cv["row_distance"]<=cv["capacity_reference"]["row_distance"]+1e-12
                        rows=sorted((r for col in a0["actual_by_column"] for r in col["actual_post_rows"]),
                                    key=lambda r:(r["column_id"],r["row"]))
                        assert rows==cv["actual"]["rows"]
                        if focus["status"]=="concentrated":
                            assert cv["actual"]["contacts"]<cv["baseline"]["contacts"]
                    else:
                        assert "coverage" not in focus
    awake=a["learning_arms"][AGREEMENT_ARMS[0]]["awake_hold"]["aging_factorial"]
    assert "aging_factorial" not in branches["paced_post_specificity"]
    base=branches["paced_post_leverage"]["aging_factorial"]
    focused=branches["paced_post_coverage"]["aging_factorial"]
    assert "origin_probe" not in awake and "origin_probe" not in base
    origin=focused["origin_probe"]; plan=origin["plan"]
    assert not origin["release_permitted"]
    assert plan["paired_contacts"]==focused["paired_contacts"]
    assert 0<=plan["mixed_closed_contacts"]<=plan["closed_contacts"]<=plan["paired_contacts"]
    assert plan["closed_contacts"]==sum(r["closed_contacts"] for r in plan["columns"])
    assert plan["paired_contacts"]==sum(r["paired_contacts"] for r in plan["columns"])
    for row in plan["columns"]:
        assert row["closed_contacts"]+row["rejected_contacts"]==row["paired_contacts"]
        assert all(r["contacts"]<=row["closed_contacts"] and r["mixed_contacts"]<=r["contacts"]
                   for r in row["by_origin"].values())
    assert plan["semantics"]=="local_signed_component_counterfactual_not_historical_undo"
    assert exp["total_physical_ticks"]==128+3*64+7*6*8+10*512+origin["physical_ticks"]
    assert origin["physical_ticks"]==(4*512 if plan["matched"] else 0)
    assert set(focused["arms"])=={age+"_"+suffix for age in ("stock","autonomous_ff") for suffix in (
        ("intact","pair_reversed","fresh_post_reversed","carried_reversed") if plan["matched"] else ("intact","pair_reversed"))}
    for f in (awake,base,focused):
        assert f["source_restored"] and not f["release_permitted"]
        assert {d["start_sha256"] for d in f["arms"].values()}=={f["anchor_sha256"]}
        for name,d in f["arms"].items():
            c=d["clock"]; w=d["wait"]
            assert w["ticks"]==512 and w["replay_attempts"]==0 and sum(w["phase_ticks"].values())==512
            assert c["calls"]==c["expected_calls"]==512*len(tiny.moe_cortex.columns)
            assert c["end_tick"]-c["start_tick"]==512
            assert c["tags_unchanged"] and c["eligibility_unchanged"] and c["protected_change_count"]==0
            assert not d["gain_reads"] and (d["recall"] is not None)==(w["end_phase"]=="awake")
            if name.startswith("stock"):
                assert c["authorized_calls"]==c["actual_decay_calls"]==0
            if d["recall"] is not None:
                assert all(r["wave69_threshold"]["all_execution_dose"]["added_l1"]==0. for r in d["recall"].values())
    if plan["matched"]:
        assert plan["status"]=="matched"
        assert plan["target_slow_l1"]>MASS_TOL
        p,q=(plan["plans"][k] for k in ("fresh_post","carried"))
        assert abs(p["slow_l1"]-q["slow_l1"])<=MASS_TOL
        assert abs(p["fast_l1"]-q["fast_l1"])<=MASS_TOL
        for k,r in plan["plans"].items():
            assert 0<r["factor"]<=1 and 0<r["contacts"]<=plan["closed_contacts"]
            assert r["slow_l1"]<=plan["target_slow_l1"]
            assert max(r["rounding_slow_l1"],r["rounding_fast_l1"],r["sum_delta_l1"])<=plan["rounding_tolerance_l1"]<=5*MASS_TOL
            for age in ("stock","autonomous_ff"):
                d=origin["comparisons"][age+"_"+k]
                assert d["before"]["slow"]["difference_l1"]==pytest.approx(r["slow_l1"],abs=MASS_TOL)
                assert d["before"]["fast"]["difference_l1"]==pytest.approx(r["fast_l1"],abs=MASS_TOL)
                assert (d["readout"] is not None)==d["matched_awake"]
                assert (d["readout"] is not None)==(focused["arms"][age+"_"+k+"_reversed"]["wait"]["awake_control_valid"]
                    and focused["arms"][age+"_intact"]["wait"]["awake_control_valid"])
            assert origin["comparisons"]["stock_"+k]["before"]==origin["comparisons"]["autonomous_ff_"+k]["before"]
        assert origin["matched_dose_and_awake"]==all(v["matched_awake"] for v in origin["comparisons"].values())
    else:
        assert origin["comparisons"]=={} and not origin["matched_dose_and_awake"]
    from ziwago.organism.retention_aging import current_aging_scope
    from ziwago.organism.threshold_recall import current_threshold_scope
    assert current_aging_scope() is None and current_threshold_scope() is None
    from tools.probes.coverage_concentration import coverage_comparison
    comparison=a["coverage_comparison"]
    assert comparison==coverage_comparison(branches) and not comparison["release_permitted"]
    assert comparison["matched_training_anchor"] and comparison["matched_cycles"]
    local=comparison["same_prewrite"]
    assert local["captures"]==local["profiled_captures"]>0
    assert local["all_profiled_rows_preserved"] and local["matched_local_post_l1"]
    assert local["coverage_row_writes"]==local["baseline_row_writes"]
    assert local["coverage_contact_writes"]<=local["baseline_contact_writes"]
    assert local["coverage_row_distance_sum"]<=local["capacity_reference_row_distance_sum"]+1e-10
    result["fixture"]={"seeds":[29,30] if replication else [19,20],"train_families":sorted(families),"train_cases":4,"protected_cases":6}
    directory=Path(os.environ.get("WAVE72_REPORT_DIR",str(tmp_path))); directory.mkdir(parents=True,exist_ok=True)
    label="replication" if replication else "primary"
    (directory/f"{label}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("WAVE72_"+label.upper()+" "+json.dumps({"physical_ticks":exp["total_physical_ticks"],
        "eval_ticks":result["eval_executed_ticks"],"origin_status":origin["status"],
        "same_prewrite":local,"policy_comparison":{k:v for k,v in comparison.items()
            if k not in ("capacity_policy","coverage_policy","same_prewrite")},
        "policy_metrics":{k:{f:v for f,v in comparison[k].items() if f not in ("paired_readout","capture_schedule")}
            for k in ("capacity_policy","coverage_policy")},
        "plan":{**plan,"columns":None,"plans":{k:{f:v for f,v in r.items() if f!="columns"} for k,r in plan["plans"].items()}},
        "mass_interaction":origin.get("mass_interaction"),"comparisons":{k:{"matched_awake":v["matched_awake"],
            "threshold":v["readout"]["threshold"]["counts"] if v["readout"] else None,
            "readout":v["readout"]["readout"]["counts"] if v["readout"] else None,
            "retention":v["readout"]["retention"] if v["readout"] else None} for k,v in origin["comparisons"].items()}},ensure_ascii=False))


def test_native_primary(tiny,tmp_path): _run(tiny,tmp_path,False)


def test_native_replication(tiny,tmp_path): _run(tiny,tmp_path,True)


@pytest.mark.parametrize("sign,sgn",[("exc",1.),("inh",-1.)])
def test_native_post_row_coverage(sign,sgn):
    from ziwago.config import USSynapseCfg
    from ziwago.core.synapse import GenesisSynapse
    from ziwago.scco.replay_qualification import preview_capture
    from ziwago.scco.coverage_concentration import plan_coverage_concentration,delta_rows
    from ziwago.scco.contact_specialization import guarded_capture
    syn=GenesisSynapse(8,4,USSynapseCfg(density=1.,sign=sign))
    syn.w_slow.fill_(.25*sgn);syn.w_fast.fill_(.1*sgn);syn.tag.fill_(.5)
    syn.w_fast[0].fill_(.2*sgn);syn.w_fast[1].fill_(.04*sgn);syn.w_fast[2].fill_(.06*sgn)
    syn.pinned_block_mask=torch.zeros_like(syn.mask);syn.pinned_block_mask[0,0]=True
    mask=torch.zeros_like(syn.mask);mask[:3,:]=True
    cue=torch.ones(8);cue[7]=0.
    items=[(0,syn,cue)];masks={id(syn):mask}
    base_factor=.05
    before={n:getattr(syn,n).clone() for n in ("w_slow","w_fast","tag","eligibility")}
    count,target=preview_capture(syn,cue,base_factor,contact_mask=mask)
    selected,receipt=plan_coverage_concentration(items,masks,base_factor,target)
    cv=receipt["coverage"]
    assert receipt["status"]=="concentrated"
    assert cv["baseline"]["row_count"]==cv["actual"]["row_count"]==3
    assert cv["capacity_reference"]["row_count"]<3
    assert cv["actual"]["contacts"]<count and cv["all_baseline_rows_preserved"]
    assert cv["row_distance"]<cv["capacity_reference"]["row_distance"]
    assert 0<=receipt["match_error_l1"]<=MASS_TOL
    assert not bool((selected[id(syn)]&~mask).any())
    assert not bool(selected[id(syn)][0,0]) and not bool(selected[id(syn)][:,7].any())
    repeated,same=plan_coverage_concentration(items,masks,base_factor,target)
    assert same==receipt and torch.equal(repeated[id(syn)],selected[id(syn)])
    one=torch.zeros_like(mask);one[:3,1]=True
    _,one_target=preview_capture(syn,cue,base_factor,contact_mask=one)
    fallback,rr=plan_coverage_concentration(items,{id(syn):one},base_factor,one_target)
    assert rr["status"]=="no_row_sparse_headroom" and torch.equal(fallback[id(syn)],one)
    assert all(torch.equal(v,getattr(syn,n)) for n,v in before.items())
    actual=guarded_capture(syn,cue,receipt["factor"],selected[id(syn)],.25)
    assert actual["applied_transfer_l1"]==pytest.approx(target,abs=MASS_TOL)
    assert actual["matching_synapses"]==receipt["planned_nonzero_contacts"]
    assert delta_rows(0,syn.w_slow-before["w_slow"])==cv["actual"]["rows"]
    outside=~selected[id(syn)]
    assert all(torch.equal(v[outside],getattr(syn,n)[outside]) for n,v in before.items())
    # Native support is still the original complement, never omitted post cells.
    prior=syn.w_slow.clone()
    guarded_capture(syn,cue,.01,~mask,.25)
    assert torch.equal(prior[mask],syn.w_slow[mask])
