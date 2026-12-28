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


from ziwago.organism.context_reinstatement import reinstate_context
from ziwago.scco.replay_mass import MASS_CAP,MASS_TOL,bounded_capture_factor


def test_native_reinstatement_norm_and_no_prefix_leak():
    ctx={"trace_status":"unique","pole_idx":0,"resonance":1.,"trace":[10,2,1]}
    cue=torch.tensor([0.,2.,0.])
    poles=torch.tensor([[1.,0.,0.]])
    q=torch.tensor([0.,0.,1.])
    a,r=reinstate_context(ctx,[10],1,cue,poles,q,"prefix_reinstate")
    b,s=reinstate_context(ctx,[10],1,cue,poles,q,"prefix_query_control")
    assert a.norm()==pytest.approx(cue.norm()) and b.norm()==pytest.approx(cue.norm())
    assert r["status"]==s["status"]=="applied" and not torch.equal(a,b)
    for context,prefix,pos,arm in ((ctx,[11],1,"prefix_reinstate"),(ctx,[],0,"prefix_reinstate"),
                                   (ctx,[10],1,"prefix_observe")):
        result,receipt=reinstate_context(context,prefix,pos,cue,poles,q,arm)
        assert torch.equal(result,cue) and receipt["alpha"]==0


def test_native_mass_cap_actual_inhibitory_and_excitatory():
    for sign,sgn in (("exc",1.),("inh",-1.)):
        syn=GenesisSynapse(3,2,USSynapseCfg(density=1.,sign=sign))
        syn.w_slow.fill_(.3*sgn);syn.w_fast.fill_(.2*sgn);syn.tag.fill_(1.)
        cue=torch.ones(3)
        before=(syn.w_slow.clone(),syn.w_fast.clone(),syn.tag.clone())
        factor,predicted=bounded_capture_factor(lambda f:preview_capture(syn,cue,f)[1],.5,.137)
        assert all(torch.equal(x,y) for x,y in zip(before,(syn.w_slow,syn.w_fast,syn.tag)))
        out,audit=audited_capture(syn,cue,factor,capture_fn=qualified_capture)
        assert out["applied_transfer_l1"]==predicted<=.137
        assert .137-predicted<MASS_TOL
        assert audit["changes_outside_cue"]==audit["consumed_without_transfer"]==0
        torch.testing.assert_close(syn.w_slow+syn.w_fast,before[0]+before[1])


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
    path=tmp_path/"wave59-anchor.pt"
    anchor=save_trace_anchor(tiny,path)
    initial=export_native_bundle(tiny)["export_sha256"]
    result=run_context_learning(tiny,corpus,keys,protected,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(protected),anchor_path=path,
        anchor_receipt=anchor,disposable=True,max_tokens=4,compare_shared_interference=True,
        shared_replication=replication,
        max_train_ticks=4096,max_eval_ticks=32768,max_seconds=1200.)
    assert export_native_bundle(tiny)["export_sha256"]==initial
    assert current_training_scope(tiny) is None and current_probe(tiny) is None and current_fresh_replay(tiny) is None
    exp=result["arms"]["fixed"]["shared_interference"]
    assert result["source_restored"] and exp["source_restored"] and exp["matched_training_ticks"]
    assert not result["release_permitted"] and not exp["release_permitted"]
    assert set(exp["arms"])==({"closure_contrast","shared_margin"} if replication else
                             {"closure_contrast","shared_suppression","shared_margin"})
    assert exp["matched_retention_cycles"]
    assert exp["total_physical_ticks"]==len(exp["arms"])*(192+3*6*8)
    for name,a in exp["arms"].items():
        assert a["training_ticks"]==192 and len(a["lessons"])==12
        assert set(a["retention"])=={"awake_hold","fresh_specific","fresh_persistent"}
        for l in a["lessons"]:
            assert l["ticks"]==16 and l["hippo_dg_ca3_before"]==l["hippo_dg_ca3_after"]
            for p in l["positions"]:
                c=p["transition_credit"]
                assert c["wave59_mode"]==name and .25<=c["gain_factor"]<=1.
                assert c["requested_fraction"]==c["wave59_base_fraction"]
        assert len({r["start_sha256"] for r in a["retention"].values()})==1
        for mode,branch in a["retention"].items():
            cumulative=0.
            assert len(branch["cycles"])==6
            for w in branch["cycles"]:
                assert sum(w["phase_ticks"].values())==8 and w["queue_provenance"]["removal_reconciled_with_attempts"]
                assert len(w["recall"])==10 and len(w["native_captures"])==w["replay_attempts"]
                for c in w["native_captures"]:
                    assert mode!="awake_hold"
                    assert c["audit"]["changes_outside_cue"]==c["audit"]["consumed_without_transfer"]==0
                    m=c["mass_receipt"]
                    assert m["cap"]==MASS_CAP and 0<=m["factor"]<=m["native_factor"]
                    assert m["before"]==pytest.approx(cumulative,abs=1e-9)
                    actual=c["transfer"]["applied_transfer_l1"]
                    cumulative+=actual
                    assert m["after"]==pytest.approx(cumulative,abs=1e-9)
                    assert actual==pytest.approx(m["predicted_l1"],abs=MASS_TOL)
                    assert any(e["tick"]==c["tick"] and e["permitted"] and e["mass_permitted"] for e in w["energy"])
            assert cumulative==pytest.approx(branch["applied_transfer_l1"],abs=1e-9)
            assert cumulative<=MASS_CAP+MASS_TOL
        for arm,panel in a["reinstatement"]["panels"].items():
            assert len(panel)==10
            for row in panel.values():
                for ledger in row["wave59_trace"]:
                    r=ledger["reinstatement"]
                    if r is not None:
                        assert r["arm"]==arm
                        if r["status"]=="applied":
                            assert ledger["position"]>0 and r["alpha"]<=.35
                            assert r["norm_after"]==pytest.approx(r["norm_before"],abs=1e-5)
    first=[a["lessons"][0]["positions"][0] for a in exp["arms"].values()]
    for k in ("score_sha256","input_sha256","receipt","physiology","gain"):
        assert all(p[k]==first[0][k] for p in first)
    result["fixture"]={"seeds":[29,30] if replication else [19,20],"train_families":sorted(families),
                      "train_cases":4,"protected_cases":6}
    directory=Path(os.environ.get("WAVE59_REPORT_DIR",str(tmp_path)))
    directory.mkdir(parents=True,exist_ok=True)
    label="replication" if replication else "primary"
    (directory/f"{label}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("WAVE59_"+label.upper()+" "+json.dumps({"physical_ticks":exp["total_physical_ticks"],
        "eval_ticks":result["eval_executed_ticks"],"arms":{k:{"credit":a["shared_credit"],
        "reinstatement":a["reinstatement"]["summary"],"mass_match":a["mass_match"],
        "round_exact":[sum(r["status"]=="correct" for r in rd["recall"].values() if r["split"]=="train") for rd in a["rounds"]],
        "retention":{m:{"distinct_by_event":b["distinct_by_event"],
        "train_exact":[sum(r["status"]=="correct" for r in w["recall"].values() if r["split"]=="train") for w in b["cycles"]]}
         for m,b in a["retention"].items()}} for k,a in exp["arms"].items()}},ensure_ascii=False))


def test_native_primary(tiny,tmp_path):
    _run(tiny,tmp_path,False)


def test_native_replication(tiny,tmp_path):
    _run(tiny,tmp_path,True)
