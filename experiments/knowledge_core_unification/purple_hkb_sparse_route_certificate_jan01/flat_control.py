"""Actual live Atlas source enumeration, independent of M's directory/pages."""
import json,time,numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import HOME
from experiments.knowledge_core_unification.hkb.content_search import distance
from experiments.knowledge_core_unification.hkb.superposition import Slot,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from fixture import fixture,route,cue_for,SOUTH
from adapter import Session

def flat(body,m,routes):
    out=[]
    for r in routes:
        prefix=(*r.location,r.predicate,r.from_role)
        candidates=[]
        for k in sorted(body._postings):
            if k[:5]!=prefix:continue
            key=k+(r.to_role,)
            f=factual(body,_probe(key))
            if not f.paired.rows:continue
            score,coverage,n=distance(r.cue,f.paired)
            if score is not None and coverage>=.5:candidates.append((score,-coverage,key,n,Slot.from_facts(key,f).proof))
        candidates.sort()
        best=candidates[0] if candidates else None
        if best is None:status="unknown";ties=0
        else:
            ties=sum(x[0]-best[0]<=.01 for x in candidates)
            status="distance_abstain" if best[0]>.4 else "ambiguous" if ties>1 else "candidate_only"
        out.append((status,candidates[:4],len(candidates),ties))
    return out
rows=[]
for d in (256,512):
 for seed in (4307,4331,4349):
  w,m,seal=fixture(seed,24,d);s=Session(seal,w.body)
  for who in sorted(w.states)[:3]:
   cue=cue_for(w,who);other=cue_for(w,"rev-"+who,SOUTH,True)
   rs=(route(HOME,cue),route(SOUTH,cue),route(SOUTH,other,True))
   # Unbound FP64 distances can differ at roundoff, especially tie ordering.
   t=time.perf_counter_ns();r=s.query(rs,max_pages=256);hdt=time.perf_counter_ns()-t
   t=time.perf_counter_ns();expected=flat(w.body,m,rs);dt=time.perf_counter_ns()-t
   for actual,(status,hits,n,ties) in zip(r.route_outputs,expected):
    assert actual.status==status and actual.eligible==n and actual.tied==ties
    # Match exact keys except genuine sub-1e-10 tie permutation; current fixture passed exact ranking.
    assert [a.address for a in actual.hits]==[h[2] for h in hits]
    assert np.allclose([a.distance for a in actual.hits],[h[0] for h in hits],rtol=0,atol=1e-10)
    assert [a.proof for a in actual.hits]==[h[4] for h in hits]
   rows.append(dict(width=d,seed=seed,who=who,branches=len(rs),equal=True,flat_live_ns=dt,shared_ns=hdt))
print(json.dumps(rows))
