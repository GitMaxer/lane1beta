"""Independent physical Wave71 certified mixed-origin paired retention contracts."""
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
from tools.probes.residual_learning import CONCENTRATION_CAPACITY,AGREEMENT_ARMS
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
    path=tmp_path/"wave71-anchor.pt"
    anchor=save_trace_anchor(tiny,path)
    initial=export_native_bundle(tiny)["export_sha256"]
    result=run_context_learning(tiny,corpus,keys,protected,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(protected),anchor_path=path,
        anchor_receipt=anchor,disposable=True,max_tokens=4,compare_origin_retention=True,
        max_train_ticks=8192,max_eval_ticks=49152,max_seconds=1800.)
    assert export_native_bundle(tiny)["export_sha256"]==initial
    assert current_training_scope(tiny) is None and current_probe(tiny) is None and current_fresh_replay(tiny) is None
    assert result["schema"]=="ziwago.native_origin_retention.v1"
    exp=result["arms"]["fixed"]["origin_retention"]
    assert result["source_restored"] and exp["source_restored"]
    assert exp["protocol"]=="native_origin_resolved_paired_retention"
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
    assert set(branches)==set(CONCENTRATION_CAPACITY)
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
                if c["selected"]=="fresh" and mode=="paced_post_leverage":
                    a0=m["allocation"]; focus=a0["concentration"]
                    assert a0["actual_post_l1"]<=focus["target_post_l1"]+MASS_TOL
                    assert focus["planned_nonzero_contacts"]<=focus["baseline_contacts"]
                    assert a0["specificity"]["support_fraction_after"]<=SUPPORT_FRACTION+LEDGER_TOL
    awake=a["learning_arms"][AGREEMENT_ARMS[0]]["awake_hold"]["aging_factorial"]
    base=branches["paced_post_specificity"]["aging_factorial"]
    focused=branches["paced_post_leverage"]["aging_factorial"]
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
    assert exp["total_physical_ticks"]==128+3*64+6*6*8+10*512+origin["physical_ticks"]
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
    result["fixture"]={"seeds":[29,30] if replication else [19,20],"train_families":sorted(families),"train_cases":4,"protected_cases":6}
    directory=Path(os.environ.get("WAVE71_REPORT_DIR",str(tmp_path))); directory.mkdir(parents=True,exist_ok=True)
    label="replication" if replication else "primary"
    (directory/f"{label}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("WAVE71_"+label.upper()+" "+json.dumps({"physical_ticks":exp["total_physical_ticks"],
        "eval_ticks":result["eval_executed_ticks"],"origin_status":origin["status"],
        "plan":{**plan,"columns":None,"plans":{k:{f:v for f,v in r.items() if f!="columns"} for k,r in plan["plans"].items()}},
        "mass_interaction":origin.get("mass_interaction"),"comparisons":{k:{"matched_awake":v["matched_awake"],
            "threshold":v["readout"]["threshold"]["counts"] if v["readout"] else None,
            "readout":v["readout"]["readout"]["counts"] if v["readout"] else None,
            "retention":v["readout"]["retention"] if v["readout"] else None} for k,v in origin["comparisons"].items()}},ensure_ascii=False))


def test_native_primary(tiny,tmp_path): _run(tiny,tmp_path,False)


def test_native_replication(tiny,tmp_path): _run(tiny,tmp_path,True)


@pytest.mark.parametrize("sign,sgn",[("exc",1.),("inh",-1.)])
@pytest.mark.parametrize("tag_reserve,expected_mixed",[(0.,0),(.25,1)])
def test_native_mixed_origin_component_reversal(sign,sgn,tag_reserve,expected_mixed):
    from types import SimpleNamespace as NS
    from ziwago.config import USSynapseCfg
    from ziwago.core.synapse import GenesisSynapse
    from ziwago.scco.replay_qualification import qualified_capture
    from ziwago.scco.compartment_journal import CompartmentReplayJournal
    from ziwago.scco.origin_pair import plan_origin_reversals,ORIGIN_MATCH
    from tools.probes.autonomous_aging import _reverse
    syn=GenesisSynapse(3,2,USSynapseCfg(density=1.,sign=sign))
    syn.w_slow.fill_(.3*sgn);syn.w_fast.fill_(.2*sgn);syn.tag.fill_(1.)
    core=NS(moe_cortex=NS(columns=[NS(w_ff=syn)]),chemistry=NS(tick=1,is_awake=True),_evaluation_depth=0)
    j=CompartmentReplayJournal(core,max_cells=6)
    cue=torch.ones(3);post=torch.tensor([[True,True,False],[False,False,False]])
    mask=torch.tensor([[True,False,False],[False,False,False]])
    def cap(mask,cohort,partition,pid):
        def fn(s,c,f,return_stats=True):
            return qualified_capture(s,c,f,return_stats=return_stats,contact_mask=mask,tag_reserve=tag_reserve)
        return j.capture(0,syn,cue,.25,fn,cohort=cohort,post_mask=partition,tick=core.chemistry.tick,presentation_id=pid)
    # Native capture consumes the tag unless the existing bounded reserve is
    # explicitly enabled. Check the real writes before expecting mixed origin;
    # never manufacture provenance or manually replenish tags.
    first=cap(mask,"fresh",post,"lesson")
    assert first["matching_synapses"]==1 and first["applied_transfer_l1"]>0
    assert bool(syn.tag[0,0]!=0)==bool(expected_mixed)
    after_fresh_s=syn.w_slow.clone();after_fresh_f=syn.w_fast.clone()
    core.chemistry.tick+=1
    second=cap(torch.tensor([[True,True,False],[False,False,False]]),"carried",None,None)
    assert second["matching_synapses"]==1+expected_mixed and second["applied_transfer_l1"]>0
    assert bool(syn.w_slow[0,0]!=after_fresh_s[0,0])==bool(expected_mixed)
    assert bool(syn.w_fast[0,0]!=after_fresh_f[0,0])==bool(expected_mixed)
    assert j.pair_writes[0]["by_origin"]["fresh_post"]["contacts"]==1
    assert j.pair_writes[1]["by_origin"]["carried"]["contacts"]==1+expected_mixed
    before={n:getattr(syn,n).clone() for n in ("w_slow","w_fast","tag","eligibility")}
    cert=j.endpoint()
    edits,plan=plan_origin_reversals(j)
    assert cert["mixed_origin_contacts"]==expected_mixed
    assert cert["exclusive_fresh_post_contacts"]==1-expected_mixed
    assert plan["matched"] and plan["mixed_closed_contacts"]==expected_mixed and plan["closed_contacts"]==2
    assert all(torch.equal(v,getattr(syn,n)) for n,v in before.items()) and j.endpoint()==cert
    assert plan["plans"]["fresh_post"]["contacts"]==1
    assert plan["plans"]["carried"]["contacts"]==1+expected_mixed
    for k in ORIGIN_MATCH:
        _reverse(core,edits[k])
        sl=float((syn.w_slow.double()-before["w_slow"].double()).abs().sum())
        fl=float((syn.w_fast.double()-before["w_fast"].double()).abs().sum())
        assert sl==pytest.approx(plan["target_slow_l1"],abs=MASS_TOL)
        assert fl==pytest.approx(sl,abs=MASS_TOL)
        assert torch.equal(syn.tag,before["tag"]) and torch.equal(syn.eligibility,before["eligibility"])
        outside=torch.ones_like(syn.mask)
        for cid,m,os,of,ns,nf in edits[k]:
            outside &= ~m
        assert torch.equal(syn.w_slow[outside],before["w_slow"][outside])
        assert torch.equal(syn.w_fast[outside],before["w_fast"][outside])
        syn.w_slow.copy_(before["w_slow"]);syn.w_fast.copy_(before["w_fast"])
    assert j.endpoint()==cert
    # A broken signed journal sum must fail closed even if native endpoints
    # still pass the original continuity certificate.
    recorded=j.fast[0]["by_origin"]["fresh_post"]["slow"]
    saved=recorded[0,0].clone();recorded[0,0]+=.001*sgn
    gone,r=plan_origin_reversals(j)
    assert not gone and not r["matched"] and r["closed_contacts"]==1
    recorded[0,0]=saved
    # Fresh component has no other support: a pin or drift closes its certificate.
    syn.pinned_block_mask=torch.zeros_like(syn.mask);syn.pinned_block_mask[0,0]=True
    gone,r=plan_origin_reversals(j)
    assert not gone and not r["matched"] and r["closed_contacts"]==1
    syn.pinned_block_mask.zero_();syn.w_fast[0,0]+=.01*sgn
    gone,r=plan_origin_reversals(j)
    assert not gone and not r["matched"] and r["closed_contacts"]==1
