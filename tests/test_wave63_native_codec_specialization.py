"""Matched physical Wave63 comparisons on two small independently seeded fixtures."""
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
from tools.probes.residual_learning import CONTACT_CAPACITY,AGREEMENT_ARMS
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
    path=tmp_path/"wave63-anchor.pt"
    anchor=save_trace_anchor(tiny,path)
    initial=export_native_bundle(tiny)["export_sha256"]
    result=run_context_learning(tiny,corpus,keys,protected,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(protected),anchor_path=path,
        anchor_receipt=anchor,disposable=True,max_tokens=4,compare_codec_specialization=True,
        max_train_ticks=4096,max_eval_ticks=32768,max_seconds=1200.)
    assert export_native_bundle(tiny)["export_sha256"]==initial
    assert current_training_scope(tiny) is None and current_probe(tiny) is None and current_fresh_replay(tiny) is None
    exp=result["arms"]["fixed"]["codec_specialization"]
    assert result["source_restored"] and exp["source_restored"]
    assert exp["codec_integration"]=="kernel_only_not_connected_to_flat"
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
                assert "codec" not in rr  # Wave63 independent contact stage, unchanged Wave62 teacher.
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
    assert set(a["capacity_branches"])==set(CONTACT_CAPACITY)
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
            lead=release["lead"]
            assert lead==release_with_lead(MASS_CAP,w["cycle"],6,mode=b["lead_mode"],applied=release["applied_before"],selected_preview=lead["selected_preview_l1"])
            if "decision_tick" in release:
                scan=next(c for c in w["native_scans"] if c["tick"]==release["decision_tick"])
                assert scan["pace_lead"]==lead and scan["predicted_l1"]==lead["selected_preview_l1"]
                assert any(e["tick"]==scan["tick"] and e["permitted"] and e["mass_permitted"] for e in w["energy"])
            for scan in w["native_scans"]:
                specialization=scan["contact_specialization"]
                assert specialization["fresh_positive_post"]<=specialization["fresh_positive_full"]
                assert specialization["fresh_post"]["union"]["predicted_l1"]<=specialization["fresh_full"]["union"]["predicted_l1"]+MASS_TOL
                for u in (specialization["fresh_full"],specialization["fresh_post"],specialization["effective"]):
                    assert u["max_single_l1"]<=u["union"]["predicted_l1"]+MASS_TOL
                    assert u["union"]["predicted_l1"]<=u["sum_candidate_l1"]+MASS_TOL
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
                sp=c["contact_specialization"]
                assert sp["selected_policy"] in ("carried","observe","post","fallback")
                if mode==CONTACT_CAPACITY[1] and c["selected"]=="fresh":
                    assert sp["selected_policy"]=="post"
                if mode==CONTACT_CAPACITY[0] and c["selected"]=="fresh":
                    assert sp["selected_policy"]=="observe"
                assert m["released_cap"]==release["released_cap"]
            assert cumulative==pytest.approx(w["cumulative_actual_l1"],abs=1e-9)
        assert cumulative==pytest.approx(b["applied_transfer_l1"],abs=1e-9) and cumulative<=MASS_CAP+MASS_TOL
        assert previous_release==MASS_CAP and b["capacity_debt"]==0
    evidence={p["receipt"]["wave57_presentation_id"]:p["wave63_contacts"]
              for l in [*a["acquisition_lessons"],*a["learning_arms"][AGREEMENT_ARMS[0]]["lessons"]]
              for p in l["positions"] if p["replay_admitted"]}
    assert evidence
    for pid,r in evidence.items():
        assert pid==r["presentation_id"] and r["columns"] and all(c["tick"]<=r["admitted_tick"] for c in r["columns"])
    for b in a["capacity_branches"].values():
        for w in b["cycles"]:
            for c in w["native_captures"]:
                if c["selected"]=="fresh": assert c["presentation_id"] in evidence
    result["fixture"]={"seeds":[29,30] if replication else [19,20],"train_families":sorted(families),
                       "train_cases":4,"protected_cases":6}
    directory=Path(os.environ.get("WAVE63_REPORT_DIR",str(tmp_path))); directory.mkdir(parents=True,exist_ok=True)
    label="replication" if replication else "primary"
    (directory/f"{label}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    def exact(panel): return {split:sum(r["status"]=="correct" for r in panel.values() if r["split"]==split) for split in ("train","protected")}
    print("WAVE63_"+label.upper()+" "+json.dumps({"physical_ticks":exp["total_physical_ticks"],
        "eval_ticks":result["eval_executed_ticks"],"bank":{k:v for k,v in a["bank"].items() if k!="entries"},
        "learning":{m:{"train":b["training"],"dose":b["residual_dose"],"trained_exact":{k:exact(v) for k,v in b["trained"]["panels"].items()},
            "retained_exact":{k:exact(v) for k,v in b["awake_hold"]["final_residual"]["panels"].items()}} for m,b in a["learning_arms"].items()},
        "teacher_comparison":{k:v["counts"] for k,v in a["teacher_comparison"].items()},"capacity":a["capacity"],
        "capacity_exact":{m:[exact(w["recall"]) for w in b["cycles"]] for m,b in a["capacity_branches"].items()}},ensure_ascii=False))


def test_native_primary(tiny,tmp_path): _run(tiny,tmp_path,False)


def test_native_replication(tiny,tmp_path): _run(tiny,tmp_path,True)


def test_codec_same_history_and_no_native_report_write():
    from ziwago.cortex.genesis_engine import ThetaGammaSpikingPhaseMultiplexer
    from ziwago.organism.codec_residual import qualify,preview
    codec=ThetaGammaSpikingPhaseMultiplexer(n_gamma_slots=1,bins_per_gamma=81)
    base=torch.zeros(64)
    def candidate(f):
        v=base.clone();v[0]=.02*f
        return v,{"status":"applied","alpha":.1*f,"norm_before":1.,"norm_after":1.}
    v,row=candidate(1.)
    out,r=qualify(codec,base,v,row,"qualified",candidate)
    assert r["codec"]["fraction"]==.5
    assert not r["codec"]["trials"][0]["distinct"] and r["codec"]["selected"]["distinct"]
    assert codec.last_encode_report==codec.last_decode_report=={}
    assert torch.equal(out,candidate(.5)[0])
    def null(f):
        v=base.clone();v[0]=.001*f
        return v,{"status":"applied","alpha":.1*f,"norm_before":1.,"norm_after":1.}
    v,row=null(1.)
    out,r=qualify(codec,base,v,row,"qualified",null)
    assert r["status"]=="codec_abstain" and r["alpha"]==0 and torch.equal(out,base)


def test_native_specialized_contact_capture():
    from ziwago.scco.contact_specialization import ContactPolicy,guarded_capture
    from ziwago.organism.trainer_handoff import data_sha256
    for sign,sgn in (("exc",1.),("inh",-1.)):
        syn=GenesisSynapse(3,2,USSynapseCfg(density=1.,sign=sign))
        syn.w_slow.fill_(.3*sgn); syn.w_fast.fill_(.2*sgn); syn.tag.fill_(1.)
        core=object(); columns=[SimpleNamespace(w_ff=syn)]
        cue=torch.ones(3)
        records=[]; fresh={}; evidence={}
        for i in range(2):
            pid=f"wave57/test/0/{i}";fresh[pid]=i+1
            records.append({"learning_receipt":{"wave57_presentation_id":pid,"wave57_admitted_tick":i+1},
                            "columns":[{"id":0,"pre":cue}]})
            evidence[pid]={"admitted_tick":i+1,"columns":{0:{"tick":i+1,"pre_sha256":data_sha256(cue),
                              "post":torch.tensor([i==0,i==1])}}}
        before=[v.clone() for v in (syn.w_slow,syn.w_fast,syn.tag)]
        full=opportunity_profile(columns,records,.5)
        policy=ContactPolicy(core,fresh,evidence,"strict")
        effective,masks,report=policy.scan(columns,records,.5,full)
        assert report["fresh_full"]["max_fraction_of_union"]==pytest.approx(1.)
        assert report["fresh_post"]["max_fraction_of_union"]==pytest.approx(.5)
        assert report["fresh_post"]["union"]["positive"]==6
        assert all(r["positive"]==3 for r in effective)
        assert all(torch.equal(a,b) for a,b in zip(before,(syn.w_slow,syn.w_fast,syn.tag)))
        result=guarded_capture(syn,cue,.5,masks[0][0],.25)
        assert result["matching_synapses"]==3
        assert result["applied_transfer_l1"]==pytest.approx(effective[0]["predicted_l1"])
        assert all(torch.equal(a[1],b[1]) for a,b in zip(before,(syn.w_slow,syn.w_fast,syn.tag)))


def test_post_empty_only_fallback_and_provenance():
    from ziwago.scco.contact_specialization import ContactPolicy
    from ziwago.organism.trainer_handoff import data_sha256
    syn=GenesisSynapse(3,2,USSynapseCfg(density=1.,sign="exc"))
    syn.w_slow.fill_(.3);syn.w_fast.fill_(.2);syn.tag.fill_(1.)
    columns=[SimpleNamespace(w_ff=syn)]
    cue=torch.ones(3);pid="wave57/test/0/0"
    record={"learning_receipt":{"wave57_presentation_id":pid,"wave57_admitted_tick":1},
            "columns":[{"id":0,"pre":cue}]}
    fresh={pid:1}
    evidence={pid:{"admitted_tick":1,"columns":{0:{"tick":1,"pre_sha256":data_sha256(cue),
                       "post":torch.zeros(2,dtype=torch.bool)}}}}
    full=opportunity_profile(columns,[record],.5)
    strict=ContactPolicy(object(),fresh,evidence,"strict")
    effective,masks,report=strict.scan(columns,[record],.5,full)
    assert effective[0]["positive"]==0 and report["policies"]==["post"]
    fallback=ContactPolicy(object(),fresh,evidence,"fallback")
    effective,masks,report=fallback.scan(columns,[record],.5,full)
    assert effective==full and masks==[{}] and report["policies"]==["fallback"]
    record["columns"][0]["pre"]=torch.tensor([1.,0.,1.])
    with pytest.raises(RuntimeError,match="cue changed"):
        fallback.scan(columns,[record],.5,full)
