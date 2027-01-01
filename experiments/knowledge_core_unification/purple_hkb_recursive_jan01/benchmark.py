import json,time,statistics,itertools,gc,tracemalloc,sys
from dataclasses import asdict
from pathlib import Path
from hashlib import sha256
from world import create,DEV,HELD
from recursive import Session,Request,Layer
from prior_dag import Session as Prior,Chain
from experiments.knowledge_core_unification.hkb.contract import encode,decode

def chains_for(q):
 return tuple(Chain(start,steps) for start in q.starts for steps in itertools.product(*(l.options for l in q.layers)) if len(steps)<=3 and all(st.location[:2]==steps[0].location[:2] for st in steps) and all(a.location[2]<=b.location[2] for a,b in zip(steps,steps[1:])))
def compare_prior(b,req,result):
 prior=Prior(b);cs=[];spans=[]
 for q in req:
  cc=chains_for(q);spans.append((len(cs),len(cs)+len(cc)));cs.extend(cc)
 # strong baseline uses exact prior source-index and path DAG, no cue geometry.
 t=time.perf_counter_ns();pr=prior.query(tuple(cs),strategy='source_index',max_paths=256);ns=time.perf_counter_ns()-t
 assert pr.status=='complete';comps=[]
 for q,out,(a,z) in zip(req,result.outcomes,spans):
  old=pr.outcomes[a:z];v={tuple(x.edges) for row in old for x in row.complete};new={tuple(x.edges) for x in (*out.completed,*out.excluded)}
  # Prior allows repeated-node walks, current conservative cycle policy refuses.
  cycles=any(len(set(path.endpoints))<len(path.endpoints) for row in old for path in row.complete)
  if not cycles:assert v==new,(v,new)
  old_unique=[row.selected for row in old if row.selected is not None];comps.append(dict(prior_routes=len(old),prior_complete=len(v),new_complete=len(new),prior_selected_count=len(old_unique),path_parity=not cycles,prior_sticky_ambiguous=sum(row.status=='ambiguous' for row in old)))
 return dict(requests=len(cs),ms=ns/1e6,wire_bytes=len(pr.wire()),computed=pr.probes_computed,used=pr.probes_used,comparisons=comps),tuple(cs),pr

def ukc(b,chains,pr,seed):
 from knowledge_core import KnowledgeCore,Evidence,Cue
 from indexed_core import IndexedKnowledge
 import numpy as np
 rng=np.random.default_rng(seed);roles=('agent','patient');o=KnowledgeCore(roles=roles)
 def scope(p,pred):return '|'.join(map(str,(*p,pred)))
 t=time.perf_counter_ns()
 for k in sorted(b._anchors):o.add_anchor(k,rng.normal(size=64))
 for sid,(pin,row) in sorted(b._active.items()):
  sc=scope((row.scope,row.context,row.time),row.predicate)
  o.observe(Evidence(sc,pin.source_id,row.event,pin.source_id,pin.group,-1,'append',tuple(zip(roles,(row.left,row.right))),1 if row.present else -1))
 idx=IndexedKnowledge(o);projection_ns=time.perf_counter_ns()-t
 rows=[];seen={}
 for i,(c,out) in enumerate(zip(chains,pr.outcomes)):
  key=(c.start,c.steps)
  if key in seen:continue
  seen[key]=True;ss=tuple((scope(st.location,st.predicate),st.from_role,st.to_role) for st in c.steps)
  sc=ss[0][0];role=ss[0][1];query=f'external-{i}';receipts=tuple((f'ext-{i}-{j}',f'ext-group-{j}') for j in range(2))
  for eid,g in receipts:o.observe_cue(sc,query,role,c.start,eid,g)
  cue=Cue(role,c.start,receipts,query)
  t=time.perf_counter_ns();ref=o.observed_path(cue,ss);rns=time.perf_counter_ns()-t
  t=time.perf_counter_ns();result=idx.observed_path(cue,ss);ins=time.perf_counter_ns()-t
  assert result==ref and not result.execution_permitted
  # Prior sticky ambiguity agrees with UKC conservative path; compare exact
  # same fixed path endpoint/abstention, not novel all-option cue ranking.
  if out.status=='composed_candidate':assert result.identity==out.selected,(out,result)
  else:assert result.identity is None,(out,result)
  rows.append(dict(start=c.start,depth=len(c.steps),prior=out.status,ukc=result.status,endpoint=result.identity,ordinary_ns=rns,index_ns=ins))
 return dict(unique_routes=len(rows),positive=sum(x['endpoint'] is not None for x in rows),refused=sum(x['endpoint'] is None for x in rows),ordinary_median_ms=statistics.median(x['ordinary_ns'] for x in rows)/1e6,index_median_ms=statistics.median(x['index_ns'] for x in rows)/1e6,project_ns=projection_ns,index_rebuilds=idx.rebuilds,rows=rows)

def expanded(r):
 edges={e.id:asdict(e) for e in r.edges};probes={p.id:p for p in r.probes}
 data=[]
 for out in r.outcomes:
  row=asdict(out)
  for k in ('completed','excluded','unresolved'):
   row[k]=[asdict(path)|{'edges':[edges[id] for id in path.edges],'failure_probe':[asdict(probes[q]) for q in path.reason if len(path.reason)==3 and type(q)is str and q in probes]} for path in getattr(out,k)]
  data.append(row)
 return encode(data)

def run(seed,do_ukc=True):
 b,s,req,truth,labels,pins,w,places,*_=create(seed);x=Session(b,s);strategies=('recursive','flat','uncached');scores={k:[] for k in strategies};results={}
 for j in range(3):
  for st in strategies[j:]+strategies[:j]:
   t=time.perf_counter_ns();r=x.query(req,strategy=st);scores[st].append((time.perf_counter_ns()-t)/1e6);results[st]=r
 r=results['recursive'];assert all(z.semantic()==r.semantic() for z in results.values());assert r.status=='complete'
 rows=[]
 for label,t,o in zip(labels,truth,r.outcomes):
  # Every incorrect admitted candidate is an explicit scientific failure.
  rows.append(dict(label=label,truth=t,status=o.status,proposal=o.proposal,complete=len(o.completed),excluded=len(o.excluded),unresolved=len(o.unresolved),certificates=[asdict(c) for c in o.cue_certificates if c]))
 assert all(o.proposal is None for t,o in zip(truth,r.outcomes) if t is None)
 pr,chains,prior=compare_prior(b,req,r);u=ukc(b,chains,prior,seed) if do_ukc else None
 # Exact equal-information byte control: expand *only* certificate references.
 payload=decode(r.wire(),limit=16*1024*1024);table=payload.pop('cue_table');used={c for out in payload['outcomes'] for c in out['cue_certificates'] if c is not None};assert used==set(table)
 for out,original in zip(payload['outcomes'],r.outcomes):
  out['cue_certificates']=[None if c is None else table[c] for c in out['cue_certificates']]
  assert encode(out['cue_certificates'])==encode([None if c is None else asdict(c) for c in original.cue_certificates])
 expanded_cues=len(encode(payload))
 metrics={}
 for st in strategies:
  rr=results[st];peak=None
  if st!='uncached':
   gc.collect();tracemalloc.start();rr=x.query(req,strategy=st);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
  metrics[st]=dict(median_ms=statistics.median(scores[st]),peak_traced=peak,computed=rr.computed,requested=rr.requested,cue_builds=rr.cue_builds,cue_uses=rr.cue_uses,wire_bytes=len(rr.wire()))
 # Actual revoke during query: previous generation and result stale, no partial result.
 pin=pins[places[0],'b-0'][0];done=[]
 def hook(i,p):
  if not done:done.append(True);b.revoke(pin)
 stale=x.query(req,hook=hook);assert stale.status=='stale' and not stale.outcomes and not stale.probes and not x.verify_current(r,req)
 fresh=Session(b,s.reseal(s.memory.refresh()));post=fresh.query(req);assert post.semantic()==fresh.query(req,strategy='flat').semantic()
 changed=sum(a.proposal!=q.proposal for a,q in zip(r.outcomes,post.outcomes));preserved=sum(a.proposal is not None and a.proposal==q.proposal for a,q in zip(r.outcomes,post.outcomes));removed=sum(a.proposal is not None and q.proposal is None for a,q in zip(r.outcomes,post.outcomes));assert not any(a.proposal is not None and q.proposal is not None and a.proposal!=q.proposal for a,q in zip(r.outcomes,post.outcomes))
 return dict(seed=seed,width=w,queries=len(req),positive=sum(t is not None for t in truth),correct=sum(t is not None and t==o.proposal for t,o in zip(truth,r.outcomes)),false=sum(o.proposal is not None and t!=o.proposal for t,o in zip(truth,r.outcomes)),total_complete=sum(len(o.completed)+len(o.excluded) for o in r.outcomes),total_excluded=sum(len(o.excluded) for o in r.outcomes),total_unresolved=sum(len(o.unresolved) for o in r.outcomes),entries=len(r.probes),edges=len(r.edges),expanded_path_bytes=len(expanded(r)),expanded_cue_bytes=expanded_cues,unique_cue_certificates=len(table),metrics=metrics,rows=rows,prior=pr,ukc=u,post_revoke=dict(stale=stale.status,changed=changed,preserved=preserved,removed=removed,after_correct=sum(t is not None and t==o.proposal for t,o in zip(truth,post.outcomes))))
if __name__=='__main__':
 stage=sys.argv[1];seeds=DEV if stage=='dev' else HELD if stage=='held' else None
 assert seeds is not None
 if stage=='held':
  for line in Path('CODE_SHA256').read_text().splitlines():h,f=line.split();assert sha256(Path(f).read_bytes()).hexdigest()==h
 results=[]
 for seed in seeds:
  result=run(seed);results.append(result);print(seed,result['correct'],result['positive'],result['false'],result['metrics'],result['post_revoke'],flush=True)
 Path(stage+'.json').write_text(json.dumps(results,sort_keys=True,separators=(',',':')))
