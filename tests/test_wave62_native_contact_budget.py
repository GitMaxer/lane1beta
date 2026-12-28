"""Matched physical Wave62 comparisons on two small independently seeded fixtures."""
import json
import os
from pathlib import Path
import pytest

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


from ziwago.organism.episodic_residual import ARMS
from tools.probes.residual_learning import LEAD_CAPACITY,AGREEMENT_ARMS
from ziwago.scco.replay_budget import contact_union_profile,release_with_lead
from ziwago.scco.replay_qualification import opportunity_profile
from ziwago.organism.episodic_residual import ResidualBank,capture_live,residual_context
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from types import SimpleNamespace
import torch
from ziwago.scco.replay_mass import MASS_CAP,MASS_TOL
from ziwago.scco.replay_pacing import released_mass


def _run(tiny,tmp_path,replication):
    if replication:
        # Distinct native cortical/SLL initialization, same exact geometry and
        # input codec. All branches start from this one seed-pinned anchor.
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
    path=tmp_path/"wave62-anchor.pt"
    anchor=save_trace_anchor(tiny,path)
    initial=export_native_bundle(tiny)["export_sha256"]
    result=run_context_learning(tiny,corpus,keys,protected,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(protected),anchor_path=path,
        anchor_receipt=anchor,disposable=True,max_tokens=4,compare_contact_budget=True,
        max_train_ticks=4096,max_eval_ticks=32768,max_seconds=1200.)
    assert export_native_bundle(tiny)["export_sha256"]==initial
    assert current_training_scope(tiny) is None and current_probe(tiny) is None and current_fresh_replay(tiny) is None
    exp=result["arms"]["fixed"]["contact_budget"]
    assert result["source_restored"] and exp["source_restored"]
    assert not result["release_permitted"] and not exp["release_permitted"]
    assert exp["matched_retention_cycles"] and exp["total_physical_ticks"]==128+3*64+6*6*8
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
                rr=r["residual"]
                if arm==AGREEMENT_ARMS[2]:
                    assert rr["agreement_gate"]
                    if rr["alpha_unqualified"] is not None:
                        assert rr["alpha"]==pytest.approx(rr["alpha_unqualified"]*max(0.,rr["residual_cosine"]))
                        assert 0<=rr["alpha"]<=rr["alpha_unqualified"]<=.25
                else:
                    assert "agreement_gate" not in rr
                if r["residual"]["status"]=="applied":
                    assert arm!=ARMS[0] and r["position"]>0
                    assert r["residual"]["stored_activity"]["last_tick"]<=a["seal_tick"]
        assert b["awake_hold"]["applied_transfer_l1"]==0 and b["awake_hold"]["final_residual"] is not None
        assert all(w["awake_control_valid"] and w["replay_attempts"]==0 for w in b["awake_hold"]["cycles"])
    assert set(a["capacity_branches"])==set(LEAD_CAPACITY)
    assert len({b["start_sha256"] for b in a["capacity_branches"].values()})==1
    for mode,b in a["capacity_branches"].items():
        cumulative=0.; previous_release=0.
        for w in b["cycles"]:
            assert w["natural_cycle"] and sum(w["phase_ticks"].values())==8
            assert w["queue_provenance"]["removal_reconciled_with_attempts"]
            release=w["release"]; base=released_mass(MASS_CAP,w["cycle"],6)
            assert previous_release<=release["released_cap"]<=MASS_CAP
            assert base<=release["released_cap"]<=base+(.5*MASS_CAP/6 if w["cycle"]<6 else 0.)+MASS_TOL
            previous_release=release["released_cap"]
            if mode==LEAD_CAPACITY[0]: assert release["released_cap"]==base
            else:
                lead=release["lead"]
                assert lead==release_with_lead(MASS_CAP,w["cycle"],6,mode=b["lead_mode"],applied=release["applied_before"],selected_preview=lead["selected_preview_l1"])
                if mode==LEAD_CAPACITY[2] and "decision_tick" in release:
                    scan=next(c for c in w["native_scans"] if c["tick"]==release["decision_tick"])
                    assert scan["pace_lead"]==lead and scan["predicted_l1"]==lead["selected_preview_l1"]
                    assert any(e["tick"]==scan["tick"] and e["permitted"] and e["mass_permitted"] for e in w["energy"])
            assert w["release"]["applied_before"]==pytest.approx(cumulative,abs=1e-9)
            for c in w["native_captures"]:
                assert c["audit"]["changes_outside_cue"]==c["audit"]["consumed_without_transfer"]==0
                m=c["mass_receipt"]; actual=c["transfer"]["applied_transfer_l1"]
                assert m["before"]==pytest.approx(cumulative,abs=1e-9)
                cumulative+=actual
                assert 0<=m["factor"]<=m["native_factor"]
                assert actual==pytest.approx(m["predicted_l1"],abs=MASS_TOL) and cumulative<=m["released_cap"]+MASS_TOL
                e=next(e for e in w["energy"] if e["tick"]==c["tick"])
                assert e["permitted"] and e["mass_permitted"]
                union=c["contact_union"]; opportunities=c["opportunity"]
                assert union["records"]==len(opportunities)
                assert union["max_single_l1"]==max((o["predicted_l1"] for o in opportunities),default=0.)
                assert union["max_single_l1"]<=union["union"]["predicted_l1"]+MASS_TOL
                assert union["union"]["predicted_l1"]<=sum(o["predicted_l1"] for o in opportunities)+MASS_TOL
                assert m["released_cap"]==release["released_cap"]
            assert cumulative==pytest.approx(w["cumulative_actual_l1"],abs=1e-9)
        assert cumulative==pytest.approx(b["applied_transfer_l1"],abs=1e-9) and cumulative<=MASS_CAP+MASS_TOL
        assert previous_release==MASS_CAP and b["capacity_debt"]==0
    result["fixture"]={"seeds":[29,30] if replication else [19,20],"train_families":sorted(families),
                       "train_cases":4,"protected_cases":6}
    directory=Path(os.environ.get("WAVE62_REPORT_DIR",str(tmp_path))); directory.mkdir(parents=True,exist_ok=True)
    label="replication" if replication else "primary"
    (directory/f"{label}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    def exact(panel): return {split:sum(r["status"]=="correct" for r in panel.values() if r["split"]==split) for split in ("train","protected")}
    print("WAVE62_"+label.upper()+" "+json.dumps({"physical_ticks":exp["total_physical_ticks"],
        "eval_ticks":result["eval_executed_ticks"],"bank":{k:v for k,v in a["bank"].items() if k!="entries"},
        "learning":{m:{"train":b["training"],"dose":b["residual_dose"],"trained_exact":{k:exact(v) for k,v in b["trained"]["panels"].items()},
            "retained_exact":{k:exact(v) for k,v in b["awake_hold"]["final_residual"]["panels"].items()}} for m,b in a["learning_arms"].items()},
        "teacher_comparison":{k:v["counts"] for k,v in a["teacher_comparison"].items()},"capacity":a["capacity"],
        "capacity_exact":{m:[exact(w["recall"]) for w in b["cycles"]] for m,b in a["capacity_branches"].items()}},ensure_ascii=False))


def test_native_primary(tiny,tmp_path): _run(tiny,tmp_path,False)


def test_native_replication(tiny,tmp_path): _run(tiny,tmp_path,True)


def test_native_unique_contact_union_and_no_write():
    for sign,sgn in (("exc",1.),("inh",-1.)):
        syn=GenesisSynapse(3,2,USSynapseCfg(density=1.,sign=sign))
        syn.w_slow.fill_(.3*sgn); syn.w_fast.fill_(.2*sgn); syn.tag.fill_(1.)
        columns=[SimpleNamespace(w_ff=syn)]
        before=[v.clone() for v in (syn.w_slow,syn.w_fast,syn.tag)]
        queue=[{"columns":[{"id":0,"pre":torch.tensor([1.,1.,0.])}]},
               {"columns":[{"id":0,"pre":torch.tensor([0.,1.,1.])}]}]
        opportunities=opportunity_profile(columns,queue,.5)
        r=contact_union_profile(columns,queue,.5,opportunities)
        assert r["union"]["positive"]==6 and sum(o["positive"] for o in opportunities)==8
        assert r["union"]["predicted_l1"]==pytest.approx(.6,abs=1e-6)
        assert r["max_fraction_of_union"]==pytest.approx(2/3)
        assert r["sum_to_union_ratio"]==pytest.approx(4/3)
        assert all(torch.equal(a,b) for a,b in zip(before,(syn.w_slow,syn.w_fast,syn.tag)))


def test_native_residual_agreement_gate_direction_and_abstention():
    e=torch.eye(64); query,cue,other=e[0],e[1],e[2]
    ro=SimpleNamespace(w_ca3_attractors=query.reshape(1,64),episode_trace=lambda idx:[10,2])
    core=SimpleNamespace(learning_enabled=True,life=SimpleNamespace(training_active=True),
                         dendritic_plateau_readout=ro,_evaluation_depth=0)
    bank=ResidualBank(core); meta={"ca3_pole_idx":0,"ca3_match_resonance":1.,"ca3_trace_status":"unique"}
    candidate,status=bank.stage(core,[],0,query+cue+other,True,meta,3,query)
    bank.consume(candidate,status,scored=True); sealed=bank.seal()
    ctx={"trace_status":"unique","pole_idx":0,"resonance":1.,"trace":[10,2]}
    probe=SimpleNamespace(arm="residual_stored",residual_bank=bank,residual_live={})
    capture_live(probe,[],0,query+cue+other+e[3],True)
    full,r=residual_context(core,probe,ctx,[10],1,2*cue,ro.w_ca3_attractors,query,cue)
    gated,s=residual_context(core,probe,ctx,[10],1,2*cue,ro.w_ca3_attractors,query,cue,agreement_gate=True)
    assert r["status"]==s["status"]=="applied" and s["alpha"]==pytest.approx(.25/2**.5)
    assert float(gated.norm())==pytest.approx(2.) and not torch.equal(full,gated)
    probe.residual_live.clear(); capture_live(probe,[],0,query+cue-other,True)
    gated,s=residual_context(core,probe,ctx,[10],1,2*cue,ro.w_ca3_attractors,query,cue,agreement_gate=True)
    assert s["status"]=="agreement_abstain" and s["alpha"]==0. and torch.equal(gated,2*cue)
    assert bank.summary()==sealed
