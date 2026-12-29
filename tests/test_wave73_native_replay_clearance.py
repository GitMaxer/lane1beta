"""Independent physical Wave73 selective fast reservoir clearance contracts."""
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
    path=tmp_path/"wave73-anchor.pt"
    anchor=save_trace_anchor(tiny,path)
    initial=export_native_bundle(tiny)["export_sha256"]
    result=run_context_learning(tiny,corpus,keys,protected,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(protected),anchor_path=path,
        anchor_receipt=anchor,disposable=True,max_tokens=4,compare_selective_clearance=True,
        max_train_ticks=8192,max_eval_ticks=49152,max_seconds=1800.)
    assert export_native_bundle(tiny)["export_sha256"]==initial
    assert current_training_scope(tiny) is None and current_probe(tiny) is None and current_fresh_replay(tiny) is None
    assert result["schema"]=="ziwago.native_selective_clearance.v1"
    exp=result["arms"]["fixed"]["selective_clearance"]
    assert result["source_restored"] and exp["source_restored"]
    assert exp["protocol"]=="native_replay_selective_fast_clearance"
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
    assert "clearance_probe" not in awake and "clearance_probe" not in base
    assert "origin_probe" not in focused
    clearance=focused["clearance_probe"]; plan=clearance["plan"]
    assert not clearance["release_permitted"] and clearance["same_rates"]
    assert 0<=plan["eligible_contacts"]<=focused["paired_contacts"]
    assert plan["eligible_contacts"]==sum(r["eligible_contacts"] for r in plan["columns"])
    assert plan["fresh_post_l1"]<=branches["paced_post_coverage"]["applied_transfer_l1"]+MASS_TOL
    assert plan["max_extra_l1"]==pytest.approx(.25*plan["fresh_post_l1"],abs=1e-12)
    assert all(0<=r["eligible_contacts"]<=r["closed_contacts"]<=r["paired_contacts"]
               for r in plan["columns"])
    assert all(0<=r["max_fraction"]<=1-.9995**float(tiny.moe_cortex.columns[r["column_id"]].pyr.cfg.dt)
               for r in plan["columns"])
    assert plan["semantics"]=="fixed_local_rates_same_endpoint_histories"
    assert exp["total_physical_ticks"]==128+3*64+7*6*8+12*512
    assert clearance["physical_ticks"]==2*512
    assert set(focused["arms"])=={age+"_"+suffix for age in ("stock","autonomous_ff","selective_ff")
                                for suffix in ("intact","pair_reversed")}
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
    for suffix in ("intact","pair_reversed"):
        clock=focused["arms"]["selective_ff_"+suffix]["clock"]
        assert clock["clearance_plan"]==plan
        assert clock["extra_fast_l1"]==clearance["actual_extra_l1"][suffix]
        assert clock["clearance_writes"]==clearance["actual_clearance_writes"][suffix]
        assert 0<=clock["extra_fast_l1"]<=plan["max_extra_l1"]+1e-12
        assert all(r["clearance_committed"] and r["clearance"]["changed_contacts"]<=r["clearance"]["eligible_contacts"]
                   for r in clock["rows"])
        assert clock["extra_fast_l1"]==sum(r["clearance"]["extra_fast_l1"] for r in clock["rows"])
        if not plan["eligible_contacts"]:
            assert clock["extra_fast_l1"]==0 and clock["clearance_writes"]==0
    assert focused["paired_mass"]["autonomous_ff"]["before"]==focused["paired_mass"]["selective_ff"]["before"]
    assert clearance["paired_matched_awake"]==all(focused["comparisons"][k]["matched_awake"] for k in (
        "autonomous_ff_pair","selective_ff_pair","selective_vs_autonomous_intact","selective_vs_autonomous_pair_reversed"))
    if clearance["paired_matched_awake"]:
        assert clearance["status"]=="MATCHED_LOCAL_RATE_FACTORIAL"
        for field in ("slow","fast","sum","effective"):
            assert clearance["paired_difference_l1_change"][field]==(
                focused["paired_mass"]["selective_ff"]["after"][field]["difference_l1"]-
                focused["paired_mass"]["autonomous_ff"]["after"][field]["difference_l1"])
        for name in ("autonomous_ff_pair_observe","selective_ff_pair_observe","selective_vs_autonomous_intact",
                     "selective_vs_autonomous_pair_reversed"):
            assert name in focused["threshold_comparisons"]
    else:
        assert clearance["paired_difference_l1_change"] is None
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
    directory=Path(os.environ.get("WAVE73_REPORT_DIR",str(tmp_path))); directory.mkdir(parents=True,exist_ok=True)
    label="replication" if replication else "primary"
    (directory/f"{label}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("WAVE73_"+label.upper()+" "+json.dumps({"physical_ticks":exp["total_physical_ticks"],
        "eval_ticks":result["eval_executed_ticks"],"same_prewrite":local,"clearance":clearance,
        "pair_mass":{k:{f:v for f,v in r["after"].items() if f!="columns"} for k,r in focused["paired_mass"].items()},
        "comparisons":{k:{"threshold":v["threshold"]["counts"],"readout":v["readout"]["counts"],
            "retention":v["retention"]} for k,v in focused["threshold_comparisons"].items()}},ensure_ascii=False))


def test_native_primary(tiny,tmp_path): _run(tiny,tmp_path,False)


def test_native_replication(tiny,tmp_path): _run(tiny,tmp_path,True)



@pytest.mark.parametrize("sign,sgn",[("exc",1.),("inh",-1.)])
@pytest.mark.parametrize("scaffold",[False,True])
def test_native_selective_clock(sign,sgn,scaffold):
    from types import SimpleNamespace as NS
    from ziwago.config import USSynapseCfg
    from ziwago.core.synapse import GenesisSynapse,SCAFFOLD_PLASTIC,SCAFFOLD_SOFT,SCAFFOLD_HARD
    from ziwago.scco.replay_qualification import qualified_capture
    from ziwago.scco.compartment_journal import CompartmentReplayJournal
    from ziwago.organism.replay_clearance import ClearancePlan
    from ziwago.organism.retention_aging import aging_scope,before_aging,after_aging,commit_clearance,current_aging_scope
    from tools.probes.autonomous_aging import _pairs,_reverse
    syn=GenesisSynapse(4,2,USSynapseCfg(density=1.,sign=sign))
    syn.w_slow.fill_(.3*sgn);syn.w_fast.fill_(.2*sgn);syn.tag.fill_(1.)
    syn.externally_clocked=True
    syn.enable_scaffold=scaffold
    syn.pinned_block_mask=torch.zeros_like(syn.mask)
    syn.pinned_block_mask[1,3]=True
    if scaffold:
        syn.scaffold_state.fill_(SCAFFOLD_PLASTIC)
        syn.scaffold_state[1,1]=SCAFFOLD_SOFT
        syn.scaffold_state[1,2]=SCAFFOLD_HARD
    core=NS(learning_enabled=True,life=NS(learning_enabled=True,training_active=False),
        moe_cortex=NS(columns=[NS(w_ff=syn,pyr=NS(cfg=NS(dt=1.)))]),
        chemistry=NS(tick=10,phase="awake",is_awake=True))
    j=CompartmentReplayJournal(core,max_cells=8)
    post=torch.zeros_like(syn.mask);post[0,0]=True
    hit=post.clone();hit[0,2]=True
    cue=torch.ones(4)
    def cap(mask,cohort,partition,pid):
        def fn(s,c,f,return_stats=True):
            return qualified_capture(s,c,f,return_stats=return_stats,contact_mask=mask,tag_reserve=.25)
        return j.capture(0,syn,cue,.25,fn,cohort=cohort,post_mask=partition,tick=core.chemistry.tick,presentation_id=pid)
    assert cap(hit,"fresh",post,"lesson")["matching_synapses"]==2
    core.chemistry.tick+=1
    carried=post.clone();carried[0,1]=True
    assert cap(carried,"carried",None,None)["matching_synapses"]==2
    source={n:getattr(syn,n).clone() for n in ("w_slow","w_fast","tag","eligibility")}
    start=core.chemistry.tick
    plan=ClearancePlan(j,4)
    assert plan.receipt["eligible_contacts"]==1
    assert 0<plan.receipt["max_extra_l1"]<=.25*j.native_l1
    mask=plan.columns[id(syn)][2]
    assert torch.equal(mask,post)
    assert all(torch.equal(v,getattr(syn,n)) for n,v in source.items())
    pairs=_pairs(j)
    # Check same rates across represented histories, both signs, physical
    # native ordinary versus additional clock; all other fast cells identical.
    for reverse in (False,True):
        vectors={}
        for mode in ("autonomous_ff","selective_ff"):
            for n,v in source.items():getattr(syn,n).copy_(v)
            core.chemistry.tick=start
            if reverse:_reverse(core,pairs)
            with aging_scope(core,mode,ticks=4,clearance_plan=plan if mode=="selective_ff" else None) as scope:
                for _ in range(4):
                    core.chemistry.tick+=1
                    r,d=before_aging(syn,clock_tick=core.chemistry.tick,dt_ms=1.,decay_weights=False,
                        plasticity_enabled=False,pre_active=False)
                    syn.advance_time(dt=1.,decay_weights=d,plasticity_enabled=False,spend_resource=True,pre_active=False)
                    commit_clearance(r,syn)
                    if mode=="selective_ff":
                        with pytest.raises(RuntimeError,match="duplicate"):
                            commit_clearance(r,syn)
                    after_aging(r,syn)
            clock=scope.summary()
            assert clock["calls"]==4==clock["actual_decay_calls"] and clock["protected_change_count"]==0
            assert torch.equal(syn.tag,source["tag"]) and torch.equal(syn.eligibility,source["eligibility"])
            assert current_aging_scope() is None
            if mode=="selective_ff":
                assert 0<clock["extra_fast_l1"]<=plan.receipt["max_extra_l1"]+1e-12
                assert clock["clearance_writes"]==4
            vectors[mode]=(syn.w_slow.clone(),syn.w_fast.clone())
        a,b=vectors["autonomous_ff"],vectors["selective_ff"]
        assert torch.equal(a[0],b[0]) and torch.equal(a[1][~post],b[1][~post])
        assert bool((b[1][post].abs()<a[1][post].abs()).all())
    for n,v in source.items():getattr(syn,n).copy_(v)
    core.chemistry.tick=start
    # Same-tick arbitrary edits are not one of the two certified endpoints.
    syn.w_fast[0,0]+=.001*sgn
    with pytest.raises(RuntimeError,match="mismatched represented"):
        with aging_scope(core,"selective_ff",ticks=4,clearance_plan=plan):pass
    syn.w_fast.copy_(source["w_fast"])
    assert current_aging_scope() is None
    # Live pin and disabled learning abstain even with a formerly valid plan.
    for enabled,pinned in ((True,True),(False,False)):
        syn.learning_enabled=enabled
        syn.pinned_block_mask[0,0]=pinned
        with aging_scope(core,"selective_ff",ticks=4,clearance_plan=plan) as scope:
            for _ in range(4):
                core.chemistry.tick+=1
                r,d=before_aging(syn,clock_tick=core.chemistry.tick,dt_ms=1.,decay_weights=False,
                    plasticity_enabled=False,pre_active=False)
                syn.advance_time(dt=1.,decay_weights=d,plasticity_enabled=False,spend_resource=True,pre_active=False)
                commit_clearance(r,syn);after_aging(r,syn)
        assert scope.summary()["extra_fast_l1"]==0 and scope.summary()["clearance_writes"]==0
        assert torch.equal(syn.w_fast[post],source["w_fast"][post])
        for n,v in source.items():getattr(syn,n).copy_(v)
        core.chemistry.tick=start
    syn.learning_enabled=True
    # Live pin and corrupted provenance independently fail closed.
    syn.pinned_block_mask[0,0]=True
    assert ClearancePlan(j,4).receipt["eligible_contacts"]==0
    syn.pinned_block_mask[0,0]=False
    j.fast[0]["by_origin"]["fresh_post"]["slow"][0,0]+=.001*sgn
    assert ClearancePlan(j,4).receipt["eligible_contacts"]==0
