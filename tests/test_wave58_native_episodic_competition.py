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


def test_native_tag_reserve_local_conservation_and_opportunity():
    for sign,sgn in (("exc",1.),("inh",-1.)):
        def make():
            s=GenesisSynapse(3,2,USSynapseCfg(density=1.,sign=sign))
            s.w_slow.fill_(.3*sgn);s.w_fast.fill_(.2*sgn);s.tag.fill_(1.)
            s.tag[:,1]=0.;s.w_fast[:,2]=0.
            return s
        a,b=make(),make()
        q=[{"columns":[{"id":0,"pre":torch.eye(3)[i]}]} for i in range(3)]
        old=(b.w_slow.clone(),b.w_fast.clone(),b.tag.clone())
        profile=opportunity_profile([SimpleNamespace(w_ff=b)],q,.1)
        assert [x["status"] for x in profile]==["positive","no_tag","no_fast"]
        assert all(torch.equal(x,y) for x,y in zip(old,(b.w_slow,b.w_fast,b.tag)))
        cue=q[0]["columns"][0]["pre"]
        expected=preview_capture(a,cue,.1)[1]
        normal,normal_audit=audited_capture(a,cue,.1,capture_fn=qualified_capture)
        def reserve(s,c,f,return_stats=True):
            return qualified_capture(s,c,f,return_stats,tag_reserve=.5)
        kept,audit=audited_capture(b,cue,.1,capture_fn=reserve)
        assert normal["applied_transfer_l1"]==kept["applied_transfer_l1"]==pytest.approx(expected)
        assert kept["reserved_contacts"]==2 and 0<kept["reserved_tag_l1"]<=.5*kept["tag_before_l1"]
        assert torch.equal(a.w_slow,b.w_slow) and torch.equal(a.w_fast,b.w_fast)
        assert torch.equal(a.tag[:,1:],b.tag[:,1:]) and torch.equal(b.tag[:,1:],old[2][:,1:])
        assert bool((b.tag[:,0]>a.tag[:,0]).all()) and bool((b.tag.abs()<=old[2].abs()).all())
        assert audit["changes_outside_cue"]==audit["consumed_without_transfer"]==0
        torch.testing.assert_close(b.w_slow+b.w_fast,old[0]+old[1])
        assert preview_capture(a,cue,.1)[1]==0. and preview_capture(b,cue,.1)[1]>0.
        # Exact binary fractions eliminate a residual caused only by rounding.
        b.w_slow[:,0]=.25*sgn;b.w_fast[:,0]=.125*sgn
        assert qualified_capture(b,cue,1.,tag_reserve=.5)["reserved_tag_l1"]==0.
        assert preview_capture(b,cue,.1)[1]==0.
        with pytest.raises(ValueError):
            qualified_capture(b,cue,.1,tag_reserve=.51)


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
    path=tmp_path/"wave58-anchor.pt"
    anchor=save_trace_anchor(tiny,path)
    initial=export_native_bundle(tiny)["export_sha256"]
    result=run_context_learning(tiny,corpus,keys,protected,
        expected_corpus_sha256=corpus.manifest["records_sha256"],
        expected_panel_sha256=panel_sha256(protected),anchor_path=path,
        anchor_receipt=anchor,disposable=True,max_tokens=4,compare_episodic_competition=True,
        competition_replication=replication,
        max_train_ticks=4096,max_eval_ticks=32768,max_seconds=1200.)
    assert export_native_bundle(tiny)["export_sha256"]==initial
    assert current_training_scope(tiny) is None and current_probe(tiny) is None and current_fresh_replay(tiny) is None
    exp=result["arms"]["fixed"]["episodic_competition"]
    assert result["source_restored"] and exp["source_restored"] and exp["matched_training_ticks"]
    assert not result["release_permitted"] and not exp["release_permitted"]
    assert set(exp["arms"])==({"closure_balance","episodic_competition"} if replication else
                             {"closure_balance","closure_contrast","episodic_competition"})
    assert exp["matched_retention_cycles"]
    assert exp["total_physical_ticks"]==len(exp["arms"])*(192+4*6*8)
    for name,a in exp["arms"].items():
        assert a["training_ticks"]==192 and len(a["lessons"])==12
        assert set(a["retention"])=={"awake_hold","fresh_specific","fresh_episodic","fresh_persistent"}
        for l in a["lessons"]:
            assert l["ticks"]==16 and l["hippo_dg_ca3_before"]==l["hippo_dg_ca3_after"]
            for p in l["positions"]:
                c=p["transition_credit"]
                assert c["episodic_mode"]==name and c["gain_factor"]<=1.
                if c["competition_extra"]:
                    assert name=="episodic_competition" and c["boundary"]=="interior"
                    assert c["kind"]=="distinct_transition" and c["competing_winner"] in c["competing_train_ids"]
                    assert c["native_contrast"]["applied_fraction"]==.25
        assert len({r["start_sha256"] for r in a["retention"].values()})==1
        for mode,branch in a["retention"].items():
            assert len(branch["cycles"])==6
            assert sum(branch["positive_by_event"].values())==branch["positive_by_cohort"].get("fresh",0)
            for w in branch["cycles"]:
                assert sum(w["phase_ticks"].values())==8 and w["queue_provenance"]["removal_reconciled_with_attempts"]
                assert len(w["recall"])==10 and len(w["native_captures"])==w["replay_attempts"]
                for probe in ("opportunity_before","opportunity_after"):
                    o=w[probe]
                    assert o["records"]==len(o["rows"])==sum(o["by_status"].values())
                    assert all(0<=r["positive"]<=r["tagged_fast"]<=r["tagged"]<=r["mutable"] for r in o["rows"])
                for c in w["native_captures"]:
                    assert c["predicted_l1"]>0
                    assert c["audit"]["changes_outside_cue"]==c["audit"]["consumed_without_transfer"]==0
                    assert c["positive"] is (c["transfer"]["applied_transfer_l1"]>0)
                    assert any(e["tick"]==c["tick"] and e["permitted"] for e in w["energy"])
                    assert 0<=c["tag_reserve"]<=.5
                    if c["tag_reserve"]:
                        assert mode=="fresh_persistent" and c["selected"]=="fresh"
                        assert c["specificity"]["lane"]=="distinct" and c["specificity"]["weak"]
                        assert c["reserve_receipts"]
                        assert sum(r["applied_transfer_l1"] for r in c["reserve_receipts"])==c["transfer"]["applied_transfer_l1"]
                        for r in c["reserve_receipts"]:
                            assert 0<=r["reserved_tag_l1"]<=.500001*r["tag_before_l1"]
                            assert 0<=r["tag_after_l1"]<=r["tag_before_l1"]
                    else:
                        assert not c["reserve_receipts"]
                    if c["selected"]=="fresh":
                        assert c["age_ticks"]==c["tick"]-c["admitted_tick"]>0
                        assert c["admitted_tick"]==a["fresh_cohort"][c["presentation_id"]]
                        assert {k:v for k,v in c["specificity"].items() if not k.startswith("prior_")}==a["specificity"][c["presentation_id"]]
                if mode=="awake_hold":
                    assert not w["native_captures"]
    first=[a["lessons"][0]["positions"][0] for a in exp["arms"].values()]
    for k in ("score_sha256","input_sha256","receipt","physiology","gain"):
        assert all(p[k]==first[0][k] for p in first)
    result["fixture"]={"seeds":[29,30] if replication else [19,20],"train_families":sorted(families),
                      "train_cases":4,"protected_cases":6}
    directory=Path(os.environ.get("WAVE58_REPORT_DIR",str(tmp_path)))
    directory.mkdir(parents=True,exist_ok=True)
    label="replication" if replication else "primary"
    (directory/f"{label}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("WAVE58_"+label.upper()+" "+json.dumps({"physical_ticks":exp["total_physical_ticks"],
        "eval_ticks":result["eval_executed_ticks"],"arms":{k:{"competition":a["competition_credit"],
        "round_exact":[sum(r["status"]=="correct" for r in rd["recall"].values() if r["split"]=="train") for rd in a["rounds"]],
        "retention":{m:{"distinct_by_event":b["distinct_by_event"],
        "train_exact":[sum(r["status"]=="correct" for r in w["recall"].values() if r["split"]=="train") for w in b["cycles"]]}
         for m,b in a["retention"].items()}} for k,a in exp["arms"].items()}},ensure_ascii=False))


def test_native_primary(tiny,tmp_path):
    _run(tiny,tmp_path,False)


def test_native_replication(tiny,tmp_path):
    _run(tiny,tmp_path,True)
