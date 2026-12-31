"""HMT-7 synthetic-only: exact HMT2 evolution, policy counterfactuals,
held/fresh transition certification and target-free ranking."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
import numpy as np
from ziwago.core import adaptive_harmonic_planning as g
from test_adaptive_harmonic_planning import PlanningFixture,LAST
from test_adaptive_harmonic_morphogenesis import chemistry


def audit():
    seeds=(4,11,19,27,42,67,103,257)
    qualifications=0;covered=0;preserved=0;roundtrips=0;ranked=0
    controls=Counter();refusals=Counter();rows=[];errors=[]
    for seed in seeds:
        f=PlanningFixture(seed,multiple=True);r=f.r;atlas=f.atlas;graph=f.graph
        rng=np.random.default_rng(seed)
        effects=(.09+float(rng.uniform(-.003,.003)),.12+float(rng.uniform(-.003,.003)))
        for start,rank,effect in ((70,0,effects[0]),(102,1,effects[1])):
            offsets=(0.,.001,-.0005,.0015,.0003,.0009,.0008)
            cases=[f.case(start+4*i,graph=graph,exploration_rank=rank,effect=effect+d)
                   for i,d in enumerate(offsets)]
            initial=graph
            graph,receipt=g.qualify(r,atlas,graph,cases[:2],cases[2:4],cases[4:6],cases[6],
                         commit_chemistry=chemistry(start+28,float(start+28)))
            assert receipt.status=="qualified",(seed,receipt)
            qualifications+=1;covered+=3
            if initial.routes:
                assert initial.routes[0].identity in {q.identity for q in graph.routes};preserved+=1
        loaded=g.restore_graph(r,atlas,json.loads(json.dumps(g.export_graph(r,atlas,graph))),origin="synthetic")
        assert loaded.identity==graph.identity;roundtrips+=1
        s=f.start(134);obs=f.observe(s,loaded,explore=False,effect=effects[1]+.0012)
        ev=g.assess(r,atlas,loaded,s,obs,targets=(10,10,10))
        assert ev.status=="adaptive_trajectory_positive"
        tr=obs.traces[4];other=obs.traces[5]
        fresh=g.discover_after(r,atlas,s,tr.windows[0],tr.chemistry[1],applied=True,policy=loaded.policy)
        without=g.discover_after(r,atlas,s,other.windows[0],other.chemistry[1],applied=False,policy=loaded.policy)
        selected=g.select(r,atlas,loaded,s,fresh)
        local=g.select(r,atlas,loaded,s,fresh,explore=True)
        assert selected.status=="certified_candidate" and selected.candidate.action.plane==3
        assert local.candidate.action.plane==0 and selected.candidate.strength<local.candidate.strength
        assert selected.candidate.action.source_tick==s.initial.tick+1
        assert fresh.state.tick==s.state.tick+1 and fresh.receipt.status[2]==g.a.ACTIVE
        assert without.receipt.status[2]==g.a.SILENT and not without.candidates
        assert g._state_sha(fresh.state)!=g._state_sha(without.state)
        assert selected.candidate.context.anchor_sha==tr.windows[0].end_sha
        assert selected.candidate.action.plane!=s.frozen_action.plane
        err=max(abs(p-q) for p,q in zip(selected.prediction,ev.metrics))
        assert err<=loaded.policy.prediction_slack;errors.append(err);ranked+=1
        for kind,expected in (("no_advantage","no_adaptive_advantage"),("retention_harm","retention_harm"),
            ("forged_selection","selection_mismatch"),("forged_fresh","fresh_transition_mismatch"),
            ("nonlocal","nonlocal_event_boundary"),("prefix","prefix_mismatch"),
            ("wrong_cue","unexpected_impulse"),("broken_chain","unmatched_chain"),
            ("sham","sham_mismatch"),("abstention_mismatch","prefix_mismatch"),
            ("closed_chemistry","frozen_unavailable")):
            z=f.case(138,kind=kind,graph=f.graph)
            res=g.assess(r,atlas,f.graph,z.start,z.observation,targets=z.targets)
            assert res.status==expected,(seed,kind,res.status)
            controls[expected]+=1
        for start,gr,expected in ((f.start(138),f.graph,"abstain_no_certified_route"),
                                  (f.start(142,continuation=2*LAST),loaded,"abstain_no_certified_route")):
            o=f.observe(start,gr,explore=False)
            assert o.traces[4].status==expected;refusals[expected]+=1
        for kind,panel,expected in (("no_advantage","fresh","nonpositive_learning_panel"),
                                    ("retention_harm","protected","protected_retention_or_coverage")):
            fit,held,protected,confirm,ch=f.panel(start=70,bad=kind,panel=panel)
            denied,rec=g.qualify(r,atlas,f.graph,fit,held,protected,confirm,commit_chemistry=ch)
            assert denied is f.graph and rec.before_sha==rec.after_sha and rec.status==expected
            refusals[expected]+=1
        rows.append(dict(seed=seed,graph_sha=loaded.identity,local_plane=local.candidate.action.plane,
            adaptive_plane=selected.candidate.action.plane,static_plane=s.frozen_action.plane,
            local_strength=local.candidate.strength,adaptive_strength=selected.candidate.strength,
            predicted_effect=list(selected.prediction),unseen_effect=list(ev.metrics),
            fresh_source_tick=selected.candidate.action.source_tick,baseline_fresh_candidates=len(without.candidates)))
    return dict(origin="synthetic_only",native_execution=False,native_graph_qualified=False,
        seeds=list(seeds),qualified_routes=qualifications,held_fresh_predictions_covered=covered,
        incumbent_routes_preserved=preserved,snapshot_roundtrips=roundtrips,
        fresh_state_and_target_free_ranked_choices=ranked,max_unseen_prediction_error=max(errors),
        adverse_controls=dict(controls),qualification_and_selection_refusals=dict(refusals),
        per_seed=rows)


if __name__=="__main__":
    print(json.dumps(audit(),sort_keys=True,indent=2))
