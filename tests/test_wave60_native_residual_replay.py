"""Matched physical Wave58 comparisons on two small independently seeded fixtures."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch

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
from ziwago.scco.replay_qualification import qualified_capture,opportunity_profile,preview_capture
from ziwago.scco.tagged_audit import audited_capture
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse


from ziwago.organism.episodic_residual import ResidualBank,orthogonal_residual,residual_context,capture_live
from ziwago.scco.replay_mass import MASS_CAP,MASS_TOL
from ziwago.scco.replay_pacing import released_mass


def test_native_residual_projection_and_owner_provenance():
    e=torch.eye(64)
    query,cue,other=e[0],e[1],e[2]
    ro=SimpleNamespace(w_ca3_attractors=query.reshape(1,64),episode_trace=lambda idx:[10,2,1])
    core=SimpleNamespace(learning_enabled=True,life=SimpleNamespace(training_active=True),
                         dendritic_plateau_readout=ro,_evaluation_depth=0)
    bank=ResidualBank(core)
    meta={"ca3_pole_idx":0,"ca3_match_resonance":1.,"ca3_trace_status":"unique"}
    candidate,status=bank.stage(core,[],0,(query+cue+other)/3**.5,True,meta,3,query)
    assert bank.consume(candidate,status,scored=False)["status"]=="unscored"
    candidate,status=bank.stage(core,[],0,(query+cue+other)/3**.5,True,meta,4,query)
    rec=bank.consume(candidate,status,scored=True)
    assert rec["status"]=="recorded" and rec["input_prefix"]==[]
    sealed=bank.seal()
    assert sealed["addresses"]==1 and sealed["counts"]["recorded"]==1
    assert bank.find(core,0,query,[10])==(None,None)
    assert bank.find(core,0,e[4],[])==(None,None)
    with pytest.raises(RuntimeError): bank.find(SimpleNamespace(),0,query,[])
    with pytest.raises(RuntimeError): bank.stage(core,[],0,other,True,meta,5,query)
    a,ratio,rank=orthogonal_residual(query+cue+other,(query,cue,cue))
    assert ratio==pytest.approx(1/3**.5) and rank==2
    torch.testing.assert_close(a.float(),other)
    assert orthogonal_residual(query+cue,(query,cue))[0] is None
    ctx={"trace_status":"unique","pole_idx":0,"resonance":1.,"trace":[10,2,1]}
    probe=SimpleNamespace(arm="residual_stored",residual_bank=bank,residual_live={})
    capture_live(probe,[],0,query+cue+e[3],True)
    stored,r=residual_context(core,probe,ctx,[10],1,2*cue,ro.w_ca3_attractors,query,cue)
    probe.arm="residual_live"
    live,s=residual_context(core,probe,ctx,[10],1,2*cue,ro.w_ca3_attractors,query,cue)
    assert r["status"]==s["status"]=="applied"
    assert r["residual_cosine"]==pytest.approx(0.) and abs(r["max_abs_basis_cosine"])<1e-8
    assert float(stored.norm())==pytest.approx(2.) and float(live.norm())==pytest.approx(2.)
    assert not torch.equal(stored,live)
    for prefix,pos in (([11],1),([],0)):
        v,r=residual_context(core,probe,ctx,prefix,pos,2*cue,ro.w_ca3_attractors,query,cue)
        assert torch.equal(v,2*cue) and r["alpha"]==0
    capture_live(probe,[],0,e[4],True)
    v,r=residual_context(core,probe,ctx,[10],1,2*cue,ro.w_ca3_attractors,query,cue)
    assert r["status"]=="missing_live" and torch.equal(v,2*cue)
    assert bank.summary()==sealed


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
    path=tmp_path/"wave60-anchor.pt"
    anchor=save_trace_anchor(tiny,path)
    initial=export_native_bundle(tiny)["export_sha256"]
    result=run_context_learning(tiny,corpus,keys,protected,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(protected),anchor_path=path,
        anchor_receipt=anchor,disposable=True,max_tokens=4,compare_residual_replay=True,
        max_train_ticks=4096,max_eval_ticks=32768,max_seconds=1200.)
    assert export_native_bundle(tiny)["export_sha256"]==initial
    assert current_training_scope(tiny) is None and current_probe(tiny) is None and current_fresh_replay(tiny) is None
    exp=result["arms"]["fixed"]["residual_replay"]
    assert result["source_restored"] and exp["source_restored"]
    assert not result["release_permitted"] and not exp["release_permitted"]
    assert exp["matched_retention_cycles"] and exp["total_physical_ticks"]==192+4*6*8
    a=exp["experiment"]
    assert a["training_ticks"]==192 and len(a["lessons"])==12
    assert a["bank"]["sealed"] and a["bank"]["addresses"]<=64
    records=[p["wave60_activity"] for l in a["lessons"] for p in l["positions"]]
    assert sum(r["status"]=="recorded" for r in records)==a["bank"]["counts"].get("recorded",0)
    for l in a["lessons"]:
        assert l["ticks"]==16 and l["hippo_dg_ca3_before"]==l["hippo_dg_ca3_after"]
        for p in l["positions"]:
            r=p["wave60_activity"]
            if r["status"]=="recorded":
                assert r["input_prefix"]==p["receipt"]["prefix_ids"]
                assert r["input_sha256"]==p["input_sha256"] and p["receipt"]["loss_status"]=="scored"
                assert r["tick"]<=a["trained_tick"]
    assert set(a["retention"])=={"awake_hold","frontloaded_persistent","paced_persistent","paced_mass_fair"}
    assert len({r["start_sha256"] for r in a["retention"].values()})==1
    for wait,branch in a["retention"].items():
        cumulative=0.
        assert len(branch["cycles"])==6
        for w in branch["cycles"]:
            assert sum(w["phase_ticks"].values())==8 and w["queue_provenance"]["removal_reconciled_with_attempts"]
            assert len(w["recall"])==10 and len(w["native_captures"])==w["replay_attempts"]
            if wait.startswith("paced"):
                assert w["release"]["released_cap"]==released_mass(MASS_CAP,w["cycle"],6)
                assert w["release"]["applied_before"]==pytest.approx(cumulative,abs=1e-9)
            else:
                assert w["release"] is None
            for c in w["native_captures"]:
                assert wait!="awake_hold"
                assert c["audit"]["changes_outside_cue"]==c["audit"]["consumed_without_transfer"]==0
                m=c["mass_receipt"]
                assert m["cap"]==MASS_CAP and 0<=m["factor"]<=m["native_factor"]
                assert m["before"]==pytest.approx(cumulative,abs=1e-9)
                actual=c["transfer"]["applied_transfer_l1"]
                cumulative+=actual
                assert m["after"]==pytest.approx(cumulative,abs=1e-9)
                assert actual==pytest.approx(m["predicted_l1"],abs=MASS_TOL)
                if wait.startswith("paced"):
                    assert m["cycle"]==w["cycle"] and cumulative<=m["released_cap"]+MASS_TOL
                    if wait=="paced_mass_fair" and c["positive"] and c["selected"]=="fresh" and c["specificity"]["lane"]=="distinct":
                        masses=c["prior_distinct_mass"]
                        minimum=min(masses.get(o["event_id"],0.) for o in c["opportunity"]
                            if o["cohort"]=="fresh" and o["lane"]=="distinct" and o["status"]=="positive")
                        assert masses.get(c["specificity"]["event_id"],0.)==minimum
                assert any(e["tick"]==c["tick"] and e["permitted"] and e["mass_permitted"] for e in w["energy"])
            assert cumulative==pytest.approx(w["cumulative_actual_l1"],abs=1e-9)
        assert cumulative==pytest.approx(branch["applied_transfer_l1"],abs=1e-9) and cumulative<=MASS_CAP+MASS_TOL
        assert branch["final_residual"] is not None
    result["fixture"]={"seeds":[29,30] if replication else [19,20],"train_families":sorted(families),
                      "train_cases":4,"protected_cases":6}
    directory=Path(os.environ.get("WAVE60_REPORT_DIR",str(tmp_path)))
    directory.mkdir(parents=True,exist_ok=True)
    label="replication" if replication else "primary"
    (directory/f"{label}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("WAVE60_"+label.upper()+" "+json.dumps({"physical_ticks":exp["total_physical_ticks"],
        "eval_ticks":result["eval_executed_ticks"],"bank":{k:v for k,v in a["bank"].items() if k!="entries"},
        "reinstatement":a["reinstatement"]["summary"],"replay":a["replay"],
        "round_exact":[sum(r["status"]=="correct" for r in rd["recall"].values() if r["split"]=="train") for rd in a["rounds"]],
        "retention":{m:{"distinct_by_event":b["distinct_by_event"],
        "train_exact":[sum(r["status"]=="correct" for r in w["recall"].values() if r["split"]=="train") for w in b["cycles"]],
        "final_residual":b["final_residual"]["summary"]} for m,b in a["retention"].items()}},ensure_ascii=False))


def test_native_primary(tiny,tmp_path):
    _run(tiny,tmp_path,False)


def test_native_replication(tiny,tmp_path):
    _run(tiny,tmp_path,True)
