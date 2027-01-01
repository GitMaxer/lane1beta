"""Actual HKB bound_world lifecycle and exact scalar parity across alternative cues."""
import json,statistics,time
from dataclasses import replace
from experiments.knowledge_core_unification.hkb.bound_world import HOME,record
from experiments.knowledge_core_unification.hkb.content_scalar import SearchGeometry
from experiments.knowledge_core_unification.hkb.lattice import Field
from fixture import fixture,route,cue_for,SOUTH
from adapter import Session

def run(seed,n,width):
  w,m,seal=fixture(seed,n,width); session=Session(seal,w.body)
  t=time.perf_counter_ns();geom=SearchGeometry(seal); geometry_ns=time.perf_counter_ns()-t
  rows=[]
  who=list(sorted(w.states))[:8]
  def pair(tag,routes,max_pages=256):
    if len(rows)%2:
      t=time.perf_counter_ns();b=session.query(routes,max_pages=max_pages,reference_geometry=geom);bns=time.perf_counter_ns()-t
      t=time.perf_counter_ns();a=session.query(routes,max_pages=max_pages);ans=time.perf_counter_ns()-t
    else:
      t=time.perf_counter_ns();a=session.query(routes,max_pages=max_pages);ans=time.perf_counter_ns()-t
      t=time.perf_counter_ns();b=session.query(routes,max_pages=max_pages,reference_geometry=geom);bns=time.perf_counter_ns()-t
    assert a.status==b.status and a.route_outputs==b.route_outputs and a.generation==b.generation and a.request_sha==b.request_sha and a.source_proofs==b.source_proofs and a.selected==b.selected
    t=time.perf_counter_ns();c=session.query(routes,max_pages=max_pages,reference_geometry=geom,adaptive=True);cns=time.perf_counter_ns()-t
    assert c.route_outputs==a.route_outputs and c.status==a.status and c.source_proofs==a.source_proofs and c.selected==a.selected
    assert not a.execution_permitted and not a.source_authority
    rows.append(dict(tag=tag,status=a.status,routes=len(routes),exact_equal=True,shared_ns=ans,scalar_ns=bns,hybrid_ns=cns,hybrid_decoded=c.pages_decoded,shared_decoded=a.pages_decoded,scalar_decoded=b.pages_decoded,union_pages=a.pages_considered,route_page_pairs=a.route_page_pairs,evidence=len(a.source_proofs),selected=a.selected))
    return a
  for i,name in enumerate(who):
    cue=cue_for(w,name);cue2=cue_for(w,who[(i+1)%len(who)])
    reverse=cue_for(w,"rev-"+name,SOUTH,True)
    pair("single",(route(HOME,cue),))
    pair("same_prefix_two_cues",(route(HOME,cue),route(HOME,cue2)))
    pair("same_prefix_four_cues",tuple(route(HOME,cue_for(w,k)) for k in (who[i],who[(i+1)%8],who[(i+2)%8],who[(i+3)%8])))
    pair("context_ambiguity",(route(HOME,cue),route(SOUTH,cue)))
    pair("direction_ambiguity",(route(HOME,cue),route(SOUTH,reverse,True)))
    pair("unknown_context",(route(("lab","other",7),cue),))
    pair("missing_reverse",(route(HOME,cue,True),))
  # Independent live evolution of source memory, unchanged source operator/no training.
  cue=cue_for(w,who[0]);route0=(route(HOME,cue),)
  before=pair("before_revision",route0);epoch=m.epoch
  pins=record(w.body,"dup","duplicate",w.states[who[0]])
  assert session.query(route0).status=="stale"
  assert not session.verify_current(before,route0)
  m=m.refresh();seal=seal.reseal(m);geom=geom.reseal(seal);session=Session(seal,w.body)
  a=pair("new_collision",route0);assert a.status=="ambiguous"
  w.body.revoke(pins[0]);assert session.query(route0).status=="stale"
  m=m.refresh();seal=seal.reseal(m);geom=geom.reseal(seal);session=Session(seal,w.body)
  a=pair("revocation",route0);assert a.selected==before.selected
  # Add an independently attested new context, then compare old and new world.
  newloc=("lab","new",7)
  record(w.body,"context-new",who[0],w.states[who[0]],place=newloc)
  assert session.query(route0).status=="stale"
  m=m.refresh();seal=seal.reseal(m);geom=geom.reseal(seal);session=Session(seal,w.body)
  a=pair("new_context",(route(newloc,cue),));assert a.selected[1][1]=="new"
  assert pair("preserved_old",route0).selected==before.selected
  return dict(seed=seed,n=n,width=width,initial_epoch=epoch,final_epoch=m.epoch,geometry_ns=geometry_ns,rows=rows)

if __name__=="__main__":
 print(json.dumps([run(seed,n,width) for seed,n in ((4301,24),(4327,48),(4337,96)) for width in (256,512)]))
