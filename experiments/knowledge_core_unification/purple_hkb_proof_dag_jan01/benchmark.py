import json,time,statistics,tracemalloc,gc
from dataclasses import asdict
from experiments.knowledge_core_unification.hkb.contract import encode
from fixture import fixture,HOME,SOUTH,ROLES
from paths import Session,Chain,Step

def full_expanded(batch,chains):
 # Fully self-contained naive branch proofs (no cross-path deduplication).
 # Track and verify union of every visited probe and edge.
 pmap={p.key:p for p in batch.probes};seen_p=set();seen_e=set()
 def materialize(p):
  seen_p.add(p.id);seen_e.update(e.id for e in p.edges)
  return asdict(p)|{"id":p.id,"edges":[asdict(e)|{"id":e.id} for e in p.edges]}
 rows=[]
 for chain,out in zip(chains,batch.outcomes):
  rr={"status":out.status,"selected":out.selected,"complete":[],"failures":[]}
  for path in out.complete:
   proof=[materialize(pmap[step.key(source)]) for step,source in zip(chain.steps,path.endpoints[:-1])]
   rr["complete"].append(asdict(path)|{"probes":proof})
  for f in out.failures:
   proof=[materialize(pmap[step.key(source)]) for step,source in zip(chain.steps[:f.step+1],f.prefix)]
   rr["failures"].append(asdict(f)|{"probes":proof})
  rows.append(rr)
 assert seen_p=={p.id for p in batch.probes} and seen_e=={e.id for e in batch.edges}
 fields={k:v for k,v in vars(batch).items() if k not in ("outcomes","probes","edges")}
 return encode(fields|{"version":"hkb.proof_paths_expanded.v1","execution_permitted":False,"source_authority":False,"outcomes":rows})

def run(seed,n,hubs):
 b,write,pins,steps,chains,truth=fixture(seed,n,hubs)
 s=Session(b)
 controls=tuple(Chain(k,steps) for k in ("fork","fork2","weak","bad","contradiction","new","alien"))
 controls+=(Chain("root-0",(steps[0],Step(SOUTH,"b",*ROLES))),)
 pairs=chains + tuple(Chain(c.start,steps[:2]) for c in chains) + controls
 variants=("lazy","uncached","flat","source_index")
 records={}
 for j in range(len(variants)):
  for strategy in variants[j:]+variants[:j]:
   t=time.perf_counter_ns();r=s.query(pairs,strategy=strategy);dt=time.perf_counter_ns()-t
   records.setdefault(strategy,[]).append((dt,r))
 a=records["lazy"][0][1]
 assert all(r.semantic()==a.semantic() for rs in records.values() for _,r in rs)
 assert all(o.status=="composed_candidate" and o.selected==truth[q.start] for q,o in zip(chains,a.outcomes))
 assert all(o.status=="composed_candidate" for o in a.outcomes[len(chains):2*len(chains)])
 assert [o.status for o in a.outcomes[-8:]]==["ambiguous","ambiguous","insufficient_evidence","explicit_absence","conflict","unknown","ungrounded","different_episode"]
 # Compare separate, repeated proof payload to canonical shared DAG. Outcome
 # headers/pins included in both models as closely matched as possible.
 e={x.id:asdict(x) for x in a.edges}
 unshared=encode([dict(status=x.status,selected=x.selected,complete=[dict(endpoints=c.endpoints,edges=[e[k] for k in c.edges]) for c in x.complete],failures=[asdict(f) for f in x.failures]) for x in a.outcomes])
 metrics={}
 for strategy in variants:
  gc.collect();tracemalloc.start();r=s.query(pairs,strategy=strategy);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
  metrics[strategy]=dict(median_ms=statistics.median(dt for dt,r in records[strategy])/1e6,computed=r.probes_computed,used=r.probes_used,flat_postings=r.flat_postings,peak_traced=peak)
 # selective actual source revisions, revoked and corrected path without rewriting others.
 pin=pins["b-mid-0"][0];b.revoke(pin)
 assert s.query(pairs).status=="stale";assert not s.verify_current(a,pairs)
 fresh=Session(b);r=fresh.query(chains)
 assert r.semantic()==fresh.query(chains,strategy="flat").semantic()
 affected=[x for c,x in zip(chains,r.outcomes) if int(c.start.split("-")[1])%hubs==0]
 preserved=[(c,x) for c,x in zip(chains,r.outcomes) if int(c.start.split("-")[1])%hubs!=0]
 assert all(x.status=="insufficient_evidence" for x in affected)
 assert all(x.selected==truth[c.start] for c,x in preserved)
 return dict(seed=seed,n=n,hubs=hubs,requests=len(pairs),held_three=len(chains),held_two=len(chains),controls=8,parity=True,dag_bytes=len(a.wire()),unshared_bytes=len(unshared),full_expanded_bytes=len(full_expanded(a,pairs)),dag_edges=len(a.edges),dag_probes=len(a.probes),metrics=metrics,affected_refused=len(affected),unaffected_preserved=len(preserved))
if __name__=="__main__":
 print(json.dumps([run(seed,n,hubs) for seed,n,hubs in ((7403,24,4),(7411,64,4),(7417,128,8))]))
