"""Independent physical Wave74 cue-local threshold excitability contracts."""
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


def _run(tiny,tmp_path,replication,*,dendritic=False,origin=False,transported=False):
    origin=origin or transported
    dendritic=dendritic or origin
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
    path=tmp_path/"wave74-anchor.pt"
    anchor=save_trace_anchor(tiny,path)
    initial=export_native_bundle(tiny)["export_sha256"]
    result=run_context_learning(tiny,corpus,keys,protected,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(protected),anchor_path=path,
        anchor_receipt=anchor,disposable=True,max_tokens=4,compare_cue_excitability=not dendritic,compare_dendritic_cue=dendritic and not origin,compare_origin_cue=origin and not transported,compare_origin_transport=transported,
        max_train_ticks=8192,max_eval_ticks=49152,max_seconds=1800.)
    assert export_native_bundle(tiny)["export_sha256"]==initial
    assert current_training_scope(tiny) is None and current_probe(tiny) is None and current_fresh_replay(tiny) is None
    assert result["schema"]==("ziwago.native_origin_transport.v1" if transported else "ziwago.native_origin_cue.v1" if origin else "ziwago.native_dendritic_cue.v1" if dendritic else "ziwago.native_cue_excitability.v1")
    exp=result["arms"]["fixed"]["cue_excitability"]
    assert result["source_restored"] and exp["source_restored"]
    assert exp["protocol"]==("native_clock_transported_origin" if transported else "native_origin_cue_competition" if origin else "native_dendritic_cue_allocation" if dendritic else "native_replay_cue_excitability")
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
    from ziwago.organism.replay_excitability import CUE_MODES,MAX_SHIFT_MV
    from tools.probes.cue_excitability import strip_cue,summarize,compare_dose,reachability
    from ziwago.organism.cue_dendritic import DENDRITIC_MODES,MAX_DENDRITIC_MV
    from ziwago.organism.replay_origin_cue import ORIGIN_MODES,MAX_ORIGIN_MV,contrast
    from tools.probes.cue_excitability import summarize_origin
    active_modes=("cue_instant",*ORIGIN_MODES) if origin else (*CUE_MODES,*(DENDRITIC_MODES if dendritic else ()))
    from ziwago.organism.threshold_recall import compare_threshold
    assert "cue_probe" not in awake and "cue_probe" not in base
    cue=focused["cue_probe"]
    assert cue["plan"]["support"]==plan and not cue["release_permitted"]
    assert cue["plan"]["max_shift_mv"]==MAX_SHIFT_MV
    if origin:
        cert=cue["plan"]["origin"]
        assert cert["qualified_contacts"]<=plan["eligible_contacts"]
        assert cert["qualified_contacts"]==sum(r["qualified_contacts"] for r in cert["columns"])
        assert cert["unique_presentations"]<=64
        assert cert["tracked_write_occurrences"]==sum(r["post_contacts"] for r in branches["paced_post_coverage"]["compartment_writes"] if r["cohort"]=="fresh")
        assert sum(r["contacts"] for r in cert["columns"])==plan["eligible_contacts"]
        assert all(r["contacts"]==r["qualified_contacts"]+r["opposing_episode_contacts"] and
                   r["qualified_fresh_slow_l1"]<=r["fresh_slow_l1"] for r in cert["columns"])
    if transported:
        from ziwago.organism.origin_transport import clock_match
        i,r=(focused["arms"]["selective_ff_"+k]["origin_transport"] for k in ("intact","pair_reversed"))
        assert cue["matched_transport_law"]==clock_match(i,r)
        assert i["contacts"]==r["contacts"]==plan["eligible_contacts"]
        for suffix,t in (("intact",i),("pair_reversed",r)):
            assert t["end_tick"]-t["start_tick"]==512
            assert t["intact"]+t["reversed"]+t["collapsed"]+t["unrecognized"]==t["contacts"]
            assert t["qualified_intact"]+t["qualified_reversed"]<=t["qualified_distinct"]<=cert["qualified_contacts"]
            assert t["initial_contrast_l1"]>=0 and t["aged_contrast_l1"]>=0
            assert all(c["calls"]==512 for c in t["columns"])
            assert t["reversed" if suffix=="intact" else "intact"]==0
            assert t["drift_contact_calls"]==0 and t["unrecognized"]==0
            arm=focused["arms"]["selective_ff_"+suffix]
            clock=arm["clock"]
            actual=[x["origin_transport"] for x in clock["rows"] if x.get("origin_transport") is not None]
            assert len(actual)==512*len(t["columns"])
            assert all(x["contacts"]==x["intact"]+x["reversed"]+x["collapsed"]+x["unrecognized"] for x in actual)
            assert t["drift_contact_calls"]==sum(x["unrecognized"] for x in actual)
            assert t["collapsed_contact_calls"]==sum(x["collapsed"] for x in actual)
    for name,d in focused["arms"].items():
        if not name.startswith("selective_ff") or d["recall"] is None:
            assert not d["cue_reads"]
            continue
        p=d["cue_reads"]
        assert set(p)=={"observe",*active_modes}
        assert d["cue_repeat"] and strip_cue(p["observe"])==d["recall"]
        for mode,panel in p.items():
            for case in panel.values():
                t=case["wave69_threshold"]
                assert t["all_execution_dose"]["added_l1"]==0
                dose=t.get("cue_dose")
                if dose is not None:
                    assert 0<=dose["actual_l1_mv"]<=dose["requested_l1_mv"]+1e-10
                    assert dose["local_spikes_gained"]<=dose["local_supra_cross_up"]<=dose["modulated_cells"]
                    if mode=="observe":
                        assert dose["actual_l1_mv"]==dose["requested_l1_mv"]==0
                for pos in t["positions"]:
                    for row in pos["rows"]:
                        q=row["cue"]
                        assert q["actual_l1_mv"]==sum(q["delta_mv"])
                        assert 0<=q["actual_l1_mv"]<=q["requested_l1_mv"]+1e-10
                        assert q["local_spikes_gained"]<=q["local_supra_cross_up"]<=q["modulated_cells"]
                        cap=MAX_ORIGIN_MV if mode in ORIGIN_MODES else MAX_DENDRITIC_MV if mode in DENDRITIC_MODES else MAX_SHIFT_MV
                        assert all(0<=d<=r<=cap+1e-12
                                   for d,r in zip(q["delta_mv"],q["requested"],strict=True))
                        assert all(d==0 or e for d,e in zip(q["delta_mv"],q["eligible"],strict=True))
                        assert all(d==x-y for d,x,y in zip(q["delta_mv"],q["stock_theta"],row["theta"],strict=True))
                        assert all((v>t)==supra for v,t,supra in zip(row["v_s"],row["theta"],row["supra"],strict=True))
                        if dendritic and mode in ("observe",*DENDRITIC_MODES):
                            receipt=q["dendritic"]
                            from ziwago.organism.cue_dendritic import proposals
                            shape=row["shape"]
                            def vec(x,dtype=torch.float64):return torch.tensor(x,dtype=dtype).reshape(shape)
                            candidates,h,transfer=proposals(vec(q["support_share"]),vec(row["stock_direct"]),
                                vec(q["eligible"],torch.bool),vec(receipt["pre_v_d"]),receipt["rest_mv"])
                            for k,v in candidates.items():
                                assert v.reshape(-1).tolist()==receipt["candidates"][k]
                            assert receipt["history_gate"]==h.reshape(-1).tolist()
                            assert receipt["reallocated_l1_mv"]==float(transfer.sum())
                            if mode in DENDRITIC_MODES:
                                assert q["requested"]==receipt["candidates"][mode]
                                assert q["requested_l1_mv"]==pytest.approx(q["nominal_local_l1_mv"],abs=1e-10)
                                if mode!="cue_dendritic_diffuse":
                                    assert all(d==0 or sh>0 for d,sh in zip(q["delta_mv"],q["support_share"],strict=True))
                        if origin:
                            o=q["origin"];b,n=row["shape"]
                            assert len(o["scores"])==b*o["episode_count"]
                            assert len(o["confidence"])==len(o["winner_index"])==b
                            for top,runner,c,idx in zip(o["top"],o["runner"],o["confidence"],o["winner_index"],strict=True):
                                assert c==pytest.approx(contrast(top,runner),abs=1e-12)
                                assert (0<=idx<o["episode_count"]) if c>0 else idx==-1
                            assert all(0<=w<=s+1e-12 and 0<=s<=u+1e-12 and 0<=u<=1. for w,s,u in zip(
                                o["winner_share"],o["pooled_share"],q["support_share"],strict=True))
                            for sample in range(b):
                                rowslice=slice(sample*n,(sample+1)*n)
                                a0,b0,c0=(o["candidates"][k][rowslice] for k in ORIGIN_MODES)
                                assert sum(b0)==pytest.approx(sum(c0),abs=1e-10)
                                assert all(0<=x<=p0+1e-12 and 0<=y<=p0+1e-12 and p0<=MAX_ORIGIN_MV
                                           for x,y,p0 in zip(b0,c0,a0,strict=True))
                            if mode in ORIGIN_MODES:
                                assert q["requested"]==o["candidates"][mode]
                                assert q["requested_l1_mv"]==pytest.approx(q["nominal_local_l1_mv"],abs=1e-10)
                            if name.endswith("pair_reversed"):
                                assert o["origin_positive_term_l1"]==0 and not any(o["confidence"])
                                if mode in ORIGIN_MODES:assert q["actual_l1_mv"]==0
                        if mode=="cue_local":
                            assert q["requested"]==q["local_nominal"]
                            assert all(d==0 or s>0 for d,s in zip(q["delta_mv"],q["support_share"],strict=True))
                        if mode=="cue_diffuse":
                            assert q["requested_l1_mv"]==pytest.approx(q["nominal_local_l1_mv"],abs=1e-10)
                        if mode=="observe":
                            assert q["actual_l1_mv"]==0 and q["stock_theta"]==row["theta"]
        suffix=name.removeprefix("selective_ff_")
        if d["wait"]["awake_control_valid"]:
            report=cue["histories"][suffix]
            assert report["observer_repeat"] and report["summaries"]=={k:summarize(v) for k,v in p.items()}
            if origin:
                assert report["dose_comparison"]==compare_dose(p["cue_origin_compete"],p["cue_origin_matched"])
                assert report["origin_summaries"]=={k:summarize_origin(v) for k,v in p.items()}
                if transported:
                    assert report["transport"]==d["origin_transport"]
                    assert cue["positive_competition_exercised"][suffix]==any(z["actual_l1_mv"]>0 for z in report["summaries"]["cue_origin_compete"].values())
                    if suffix=="intact" and report["transport"]["qualified_intact"]:
                        assert sum(z["origin_retained_contacts"] for z in report["origin_summaries"]["observe"].values())>0
                if suffix=="pair_reversed":
                    for mode in ORIGIN_MODES:
                        assert all(v["wave69_threshold"].get("cue_dose",{}).get("actual_l1_mv",0.)==0. for v in p[mode].values())
                        assert strip_cue(p[mode],strip_mode=True)==strip_cue(p["observe"],strip_mode=True)
            else:
                assert report["dose_comparison"]==compare_dose(p["cue_local"],p["cue_diffuse"])
            if dendritic and not origin:
                assert report["reachability"]==reachability(p["observe"])
                assert report["dendritic_dose_comparison"]=={
                    k:compare_dose(p["cue_dendritic"],p[k]) for k in ("cue_instant","cue_dendritic_diffuse")}
            for mode in active_modes:
                assert cue["within_history"][suffix][mode]["threshold"]==compare_threshold(p["observe"],p[mode])
    if cue["matched_awake"]:
        assert cue["status"]==("MATCHED_TRANSPORTED_CUE_FACTORIAL" if transported else "MATCHED_CUE_FACTORIAL")
        assert set(cue["paired"])=={"observe",*active_modes}
        for mode in ("observe",*active_modes):
            x,y=(focused["arms"]["selective_ff_"+k]["cue_reads"][mode] for k in ("pair_reversed","intact"))
            assert cue["paired"][mode]["threshold"]==compare_threshold(x,y)
    else:
        assert not cue["paired"]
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
    if origin:
        result["fixture"]["host_seed"]=290030 if replication else 190020
        result["fixture"]["torch_threads"]=torch.get_num_threads()
        result["fixture"]["python_hashseed"]=os.environ.get("PYTHONHASHSEED")
    directory=Path(os.environ.get("WAVE77_REPORT_DIR" if transported else "WAVE76_REPORT_DIR" if origin else "WAVE75_REPORT_DIR" if dendritic else "WAVE74_REPORT_DIR",str(tmp_path))); directory.mkdir(parents=True,exist_ok=True)
    label="replication" if replication else "primary"
    (directory/f"{label}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    def compact(c):
        return {k:{"threshold":v["threshold"]["counts"],"readout":v["readout"]["counts"],
                   "retention":v["retention"]} for k,v in c.items()}
    print(("WAVE77_" if transported else "WAVE76_" if origin else "WAVE75_" if dendritic else "WAVE74_")+label.upper()+" "+json.dumps({"physical_ticks":exp["total_physical_ticks"],
        "eval_ticks":result["eval_executed_ticks"],"same_prewrite":local,"clearance":clearance,
        "cue_status":cue["status"],"cue_plan":cue["plan"],"histories":cue["histories"],
        "within_history":{k:compact(v) for k,v in cue["within_history"].items()},
        "paired":compact(cue["paired"]),
        **({"matched_transport_law":cue["matched_transport_law"],"positive_competition_exercised":cue["positive_competition_exercised"],
            "fixture":result["fixture"],"anchor_sha256":result["anchor_sha256"]} if transported else {})},ensure_ascii=False))


def test_native_primary(tiny,tmp_path): _run(tiny,tmp_path,False)


def test_native_replication(tiny,tmp_path): _run(tiny,tmp_path,True)




@pytest.mark.parametrize("sparse",[False,True])
@pytest.mark.parametrize("sign,sgn",[("exc",1.),("inh",-1.)])
def test_native_cue_threshold(sparse,sign,sgn):
    from types import SimpleNamespace as NS
    from ziwago.config import USSynapseCfg,USNeuronCfg
    from ziwago.core.synapse import GenesisSynapse
    from ziwago.core.neuron import USNeuronPool
    from ziwago.scco.replay_qualification import qualified_capture
    from ziwago.scco.compartment_journal import CompartmentReplayJournal
    from ziwago.organism.replay_clearance import ClearancePlan
    from ziwago.organism.replay_excitability import ReplayCuePlan,MAX_SHIFT_MV
    from ziwago.organism.threshold_recall import threshold_scope,start_ff,record_basal,current_threshold_scope
    syn=GenesisSynapse(4,5,USSynapseCfg(density=1.,sign=sign))
    syn.w_slow.fill_(.25*sgn);syn.w_fast.fill_(.1*sgn);syn.tag.fill_(1.)
    syn.enable_block_sparse=sparse
    p=USNeuronPool(5,USNeuronCfg(stochastic=False))
    p.reset_state(1)
    col=NS(w_ff=syn,pyr=p)
    core=NS(learning_enabled=True,life=NS(learning_enabled=True,training_active=False),
        moe_cortex=NS(columns=[col]),chemistry=NS(tick=10,phase="awake",is_awake=True))
    j=CompartmentReplayJournal(core,max_cells=20)
    mask=torch.zeros_like(syn.mask)
    mask[0,0]=mask[1,1]=mask[2,0]=mask[3,0]=True
    def capture(s,c,f,return_stats=True):
        return qualified_capture(s,c,f,return_stats=return_stats,contact_mask=mask,tag_reserve=.25)
    r=j.capture(0,syn,torch.ones(4),.25,capture,cohort="fresh",post_mask=mask,tick=10,presentation_id="lesson")
    assert r["matching_synapses"]==4
    plan=ReplayCuePlan(ClearancePlan(j,512))
    assert plan.receipt["support"]["eligible_contacts"]==4
    core._evaluation_depth=1;core.learning_enabled=core.life.learning_enabled=False
    syn.learning_enabled=False
    before={n:getattr(syn,n).clone() for n in ("w_slow","w_fast","tag","eligibility")}
    x=torch.tensor([[1.,0.,0.,0.]])
    results={}
    native_rows={}
    for mode in ("observe","cue_local","cue_diffuse"):
        p.reset_state(1)
        p.energy[0,2]=.4;p.refr[0,3]=2.
        raw,gate=syn.drive(x,return_transmission_gate=True)
        direct=raw.clamp_min(0.)*4.
        with threshold_scope(core,mode,cue_plan=plan) as scope:
            applied=start_ff(col,direct,exclusive=True,x=x,gate=gate,raw=raw)
            assert applied is direct
            zeros=torch.zeros_like(direct)
            record_basal(col,applied,zeros,zeros)
            out=p.step(applied,zeros,zeros)
        assert current_threshold_scope() is None
        row=scope.rows[0];q=row["cue"]
        assert row["theta"]==out.theta_eff.reshape(-1).tolist()
        assert row["spikes"]==out.s.bool().reshape(-1).tolist()
        assert q["delta_mv"][2]==q["delta_mv"][3]==0.
        assert all(0<=d<=MAX_SHIFT_MV for d in q["delta_mv"])
        results[mode]=q
        native_rows[mode]=row
    a,b,c=(results[m] for m in ("observe","cue_local","cue_diffuse"))
    assert a["actual_l1_mv"]==0.
    assert b["nominal_local_l1_mv"]==pytest.approx(c["requested_l1_mv"],abs=1e-10)
    if sign=="exc":
        assert b["support_share"][0]>0 and b["support_share"][1]==0
        assert b["delta_mv"][0]>0 and b["delta_mv"][1:]==[0.]*4
        assert c["delta_mv"][1]>0 and c["delta_mv"][4]>0
        assert b["actual_l1_mv"]==pytest.approx(c["actual_l1_mv"],abs=5e-5)
    else:
        assert b["actual_l1_mv"]==c["actual_l1_mv"]==0.
    if sign=="exc":
        # Purpose-built unit fixture only: place one initial threshold halfway
        # inside the observed allowed shift, then use the real hard comparator.
        # The full experiment does not inspect gaps to choose its intervention.
        passive=native_rows["observe"]
        offset=passive["v_s"][0]-a["stock_theta"][0]+b["delta_mv"][0]*.5
        observed={}
        for mode in ("observe","cue_local"):
            p.reset_state(1);p.energy[0,2]=.4;p.refr[0,3]=2.
            p.theta[0,0]+=offset
            raw,gate=syn.drive(x,return_transmission_gate=True);direct=raw.clamp_min(0.)*4.
            with threshold_scope(core,mode,cue_plan=plan) as scope:
                applied=start_ff(col,direct,exclusive=True,x=x,gate=gate,raw=raw)
                z=torch.zeros_like(applied);record_basal(col,applied,z,z)
                out=p.step(applied,z,z)
            observed[mode]=scope.rows[0]
        assert observed["observe"]["v_s"][0]==observed["cue_local"]["v_s"][0]
        assert not observed["observe"]["spikes"][0] and observed["cue_local"]["spikes"][0]
        assert observed["cue_local"]["cue"]["local_spikes_gained"]==1

        # A live pin suppresses even a previously certified selected contact.
        syn.pinned_block_mask=mask.clone()
        p.reset_state(1)
        raw,gate=syn.drive(x,return_transmission_gate=True);direct=raw.clamp_min(0.)*4.
        with threshold_scope(core,"cue_local",cue_plan=plan) as scope:
            applied=start_ff(col,direct,exclusive=True,x=x,gate=gate,raw=raw)
            z=torch.zeros_like(applied);record_basal(col,applied,z,z);p.step(applied,z,z)
        assert scope.rows[0]["cue"]["actual_l1_mv"]==scope.rows[0]["cue"]["open_contact_samples"]==0
        syn.pinned_block_mask.zero_()
    assert all(torch.equal(v,getattr(syn,n)) for n,v in before.items())
    # Cold cue after a materialized drive must not use a stale weight buffer.
    p.reset_state(1)
    raw,gate=syn.drive(torch.zeros_like(x),return_transmission_gate=True)
    direct=raw.clamp_min(0.)*4.
    with threshold_scope(core,"cue_local",cue_plan=plan) as scope:
        applied=start_ff(col,direct,exclusive=True,x=torch.zeros_like(x),gate=gate,raw=raw)
        record_basal(col,applied,direct,direct)
        p.step(applied,direct,direct)
    assert scope.rows[0]["cue"]["actual_l1_mv"]==0.
    assert scope.rows[0]["cue"]["open_contact_samples"]==0

def test_native_round_toward_zero_and_per_sample_dose():
    from ziwago.organism.replay_excitability import threshold_proposal,apply_proposal
    share=torch.tensor([[1.,.1,0.],[0.,.4,1.]])
    direct=torch.tensor([[1.,2.,3.],[1.,0.,1.]])
    eligible=torch.tensor([[True,False,True],[True,True,True]])
    local,_,_=threshold_proposal("cue_local",share,direct,eligible)
    diffuse,reference,_=threshold_proposal("cue_diffuse",share,direct,eligible)
    assert torch.equal(local,reference)
    assert torch.allclose(local.sum(1),diffuse.sum(1),rtol=0.,atol=1e-10)
    assert bool((diffuse[~eligible]==0).all()) and diffuse[1,1]==0
    theta=torch.full_like(direct,-51.8)
    for proposal in (local,diffuse,torch.full_like(local,1e-10)):
        shifted,actual=apply_proposal(theta,proposal)
        assert bool((actual<=proposal).all()) and bool((actual>=0).all())
        assert torch.equal(theta.double()-shifted.double(),actual)
