"""HMT-6 synthetic-only qualification, selection, and hostile controls."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
import numpy as np
from ziwago.core import predictive_harmonic_composition as c
from test_predictive_harmonic_composition import CompositionFixture,observation_fixture
from test_adaptive_harmonic_morphogenesis import chemistry


def audit():
    seeds=(4,11,19,27,42,67,103,257)
    qualified=0;rows=[];retained=0;correct=0;roundtrips=0
    controls=Counter();refused=Counter();held_and_fresh=0
    prediction_errors=[];lower_slacks=[]
    vocab=(10,11,12);v=np.arange(64,dtype=float)/64
    for seed in seeds:
        f=CompositionFixture(seed,planes=(0,1,2));r=f.r;atlas=f.atlas;graph=f.graph
        rng=np.random.default_rng(seed)
        # Controlled score law differs by seed; fit and future validation
        # are chronologically separate and differ by a predeclared small
        # perturbation. This is not a learned native language score.
        base0=.065+float(rng.uniform(-.003,.003))
        base1=.090+float(rng.uniform(-.003,.003))
        for start,planes,ab in ((50,(0,1),base0),(82,(1,2),base1)):
            offsets=(0.,.001,-.0005,.0015,.0003,.0009,.0008)
            cases=[f.case(start+4*i,planes=planes,ab=ab+delta) for i,delta in enumerate(offsets)]
            fit,held,protected,fresh=cases[:2],cases[2:4],cases[4:6],cases[6]
            old=graph
            graph,receipt=c.qualify(r,atlas,graph,fit,held,protected,fresh,
                                   commit_chemistry=chemistry(start+28,float(start+28)))
            assert receipt.status=="qualified"
            qualified+=1;held_and_fresh+=3
            if old.edges:
                assert old.edges[0].identity in {e.identity for e in graph.edges}
                retained+=1
        loaded=c.restore_graph(r,atlas,json.loads(json.dumps(c.export_graph(r,atlas,graph))),origin="synthetic")
        assert loaded.identity==graph.identity;roundtrips+=1
        queries=f.queries(114)
        preds,rejects=c.predict(r,atlas,loaded,queries,v,vocabulary=vocab)
        assert len(preds)==2 and len(rejects)==1 and rejects[0][1]=="unqualified_pair"
        refused[rejects[0][1]]+=1
        pred=preds[0];assert tuple(q.action.plane for q in pred.plan.queries)==(1,2)
        assert pred.direction=="AB";correct+=1
        # An additional synthetic test, never used in either edge fit
        # or qualification. Score separately after the target-free ranking.
        ev=c.assess(r,atlas,pred.plan,observation_fixture(pred.plan,ab=base1+.0012),targets=vocab[:1]*3)
        assert ev.status=="ordered_synergy" and ev.direction==pred.direction
        err=abs(ev.metrics[0]-pred.predicted_gain)
        slack=ev.metrics[0]-pred.empirical_lower
        assert err<=graph.policy.prediction_slack and slack>=0
        prediction_errors.append(err);lower_slacks.append(slack)
        for kwargs,reason in ((dict(vocabulary=(10,12,11)),"vocabulary_changed"),
                              (dict(vocabulary=vocab,dwell=2),"horizon_changed")):
            pp,rr=c.predict(r,atlas,loaded,queries,v,**kwargs)
            assert not pp and sum(s==reason for _,s in rr)==2
            refused[reason]+=2
        pp,rr=c.predict(r,atlas,loaded,queries,2*v,vocabulary=vocab)
        assert not pp and sum(s=="outside_prediction_context" for _,s in rr)==2
        refused["outside_prediction_context"]+=2
        for kind,expected in (
            ("additive","no_compositional_advantage"),("position_confound","no_compositional_advantage"),
            ("chem_closed","chemistry_closed"),("eventless","eventless_window"),("boundary","event_boundary"),
            ("broken_chain","unmatched_chain"),("wrong_cue","unexpected_impulse"),
            ("prefix_mismatch","prefix_mismatch"),("sham","sham_mismatch"),
            ("no_local","missing_local_delivery"),("retention_harm","retention_harm")):
            case=f.case(118,kind=kind)
            outcome=c.assess(r,atlas,case.plan,case.observation,targets=case.targets)
            assert outcome.status==expected,(kind,outcome)
            controls[outcome.status]+=1
        for kind,panel,expected in (("prediction_miss","held","prediction_miss"),
            ("reverse","held","order_conflict"),("retention_harm","protected","protected_retention_or_coverage"),
            ("additive","fresh","nonpositive_learning_panel")):
            fit,held,protected,fresh,tick=f.panel(start=50,kind=kind,bad_panel=panel)
            denied,rec=c.qualify(r,atlas,f.graph,fit,held,protected,fresh,
                                   commit_chemistry=chemistry(tick,float(tick)))
            assert denied is f.graph and rec.before_sha==rec.after_sha and rec.status==expected
            refused[rec.status]+=1
        rows.append(dict(seed=seed,graph_sha=loaded.identity,predicted_gain=pred.predicted_gain,
                         empirical_lower=pred.empirical_lower,unseen_gain=ev.metrics[0],
                         unseen_interaction=ev.metrics[1],unseen_adjusted_order=ev.metrics[2]))
    return dict(origin="synthetic_only",native_execution=False,native_graph_qualified=False,
        seeds=list(seeds),qualified_edges=qualified,held_and_fresh_predictions_covered=held_and_fresh,
        correct_ranked_choice=correct,incumbent_edges_preserved=retained,snapshot_roundtrips=roundtrips,
        max_unseen_prediction_error=max(prediction_errors),min_unseen_lower_slack=min(lower_slacks),
        adverse_factorial_controls=dict(controls),admission_and_retrieval_refusals=dict(refused),
        per_seed=rows)


if __name__=="__main__":
    print(json.dumps(audit(),sort_keys=True,indent=2))
