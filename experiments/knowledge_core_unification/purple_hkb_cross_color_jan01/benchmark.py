"""Independent actual-codec bridge qualification, compact size/cost and epoch guard."""
import json,time,statistics,sys
from pathlib import Path
from hashlib import sha256
from bridge import *
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.test_interface import boot,key,add
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write
from experiments.knowledge_core_unification.hkb.bound_world import HOME
from experiments.knowledge_core_unification.hkb.superposition import _probe,Memory
from experiments.knowledge_core_unification.hkb.hybrid_pages import HybridMemory
from experiments.knowledge_core_unification.hkb.budget_pages import BudgetMemory
from experiments.knowledge_core_unification.hkb.joint import factual
from world import create as branch_world
import world as branch_module
DEV=(('stock',18801),('hybrid',18803),('budget',18807));HELD=(('stock',18901),('stock',18907),('hybrid',18911),('hybrid',18913),('budget',18917),('budget',18919))
# Branch fixtures used only for graph-only epoch tests, separate from read worlds.
BRANCH_DEV=(59003,59009,59011);BRANCH_HELD=(59201,59203,59207,59211,59213,59219);branch_module.DEV=BRANCH_DEV;branch_module.HELD=BRANCH_HELD

def med(fn,n=3):
 values=[];result=None
 for _ in range(n):t=time.perf_counter_ns();result=fn();values.append(time.perf_counter_ns()-t)
 return statistics.median(values)/1e6,result

def epoch_trial(kind,seed):
 b,s,req,truth,labels,pins,w,places,fixed,roots,mids=branch_world(seed,n=4)
 if kind=='stock':memory=s.memory
 elif kind=='hybrid':memory=HybridMemory.acquire(b,('a','b','c'),seed=seed,width=w)
 else:memory=BudgetMemory.acquire(b,('a','b','c'),seed=seed,budget=200000,optimize='memory')
 body=BodyInterface(memory,b);routes=(Route(places[0],'b','agent','patient',req[0].layers[1].cue),);old=issue_proposal(body,routes);before=body._state();ops=[]
 for pin in pins[places[0],'a-1-one']:
  o=next(decode(raw) for op,raw in reversed(b._journal) if op=='write' and decode(raw)['source']==pin[0]);o['event']='north-extra-competitor';o['source']=o['event']+'.'+o['group'];o['right']=roots[0].rsplit('-',2)[0]+'-ghost';o['revision']=0;ops.append(Write(encode(o),None))
 change=body.write(tuple(ops));after=body._state();assert change.status=='source_and_memory_current';assert after[0]>before[0];assert receive_proposal(old,body,routes).status=='stale_or_wrong_directory';new=issue_proposal(body,routes);assert receive_proposal(new,body,routes).canonical==new
 return dict(seed=seed,kind=kind,before=before,after=after,same_M=before[1]==after[1],same_directory=before[2]==after[2],stale_status='stale_or_wrong_directory',after_receipt=receive_proposal(new,body,routes).status)

def run(kind,seed,branch_seed,example=False):
 w,b=boot(kind,seed);rows=[];bytes_rows=[];errors=[]
 for i in range(12):
  q=_probe(key(f'held-{i}')).wire();raw=issue_read(b,q);comp=pack_snapshot(raw);assert unpack_snapshot(comp)==raw;v=receive_read(comp,b,q);assert v.status=='verified_source_receipt';x=parse(raw);assert encode(x['body'])==b.read(q).wire() and x['lanes']['blue']['status']=='recovered' and not v.execution_permitted
  rel={r[0]:.5 for r in x['lanes']['blue']['rows']}
  for width in (256,512):
   p=blue_projection(v,rel,b,q,width=width);errors.append(dict(width=width,occupancy_error=p['max_occupancy_error'],reliability_error=p['max_reliability_error']))
  cue=factual(w.body,_probe(key(f'held-{i}'))).paired;routes=(Route(HOME,'sense','agent','patient',cue),);pr=issue_proposal(b,routes,top_k=4);pc=pack_snapshot(pr);pv=receive_proposal(pc,b,routes,top_k=4);assert pv.canonical==pr and unpack_snapshot(pc)==pr and encode(parse(pr)['body'])==b.propose(routes,top_k=4).wire()
  rows.append(dict(identity=f'held-{i}',source_status=x['body']['factual']['status'],geometry_status=x['body']['geometry']['status'],proposal_status=parse(pr)['body']['status'],candidate=parse(pr)['body']['selected'],read_body_bytes=len(encode(x['body'])),read_envelope_bytes=len(raw),read_compact_bytes=len(comp),proposal_body_bytes=len(encode(parse(pr)['body'])),proposal_envelope_bytes=len(pr),proposal_compact_bytes=len(pc)))
 cue=factual(w.body,_probe(key('held-0'))).paired
 # Multiple correlated geometric alternatives are *not* independent source
 # group evidence. Distinct perturbation/role contexts preserve each lane.
 variants=[]
 for i in range(16):
  alpha=.002*i;f=Field(tuple((k,l,tuple((1-alpha)*np.asarray(v)+alpha/3)) for k,l,v in cue.rows));variants.append(Route(HOME,'sense','agent','patient',f))
 for n in (1,4,16):
  routes=tuple(variants[:n]);im,raw=med(lambda:issue_proposal(b,routes,top_k=4));em,compact=med(lambda:pack_snapshot(raw));dm,restored=med(lambda:unpack_snapshot(compact));vm,v=med(lambda:receive_proposal(compact,b,routes,top_k=4));assert restored==raw and v.canonical==raw
  p=parse(raw);assert encode(p['body'])==b.propose(routes,top_k=4).wire();assert v.status in ('verified_resonance_only','verified_proposal_refusal');bytes_rows.append(dict(routes=n,body_bytes=len(encode(p['body'])),bridge_bytes=len(raw),compact_bytes=len(compact),saved=1-len(compact)/len(raw),issue_ms=im,pack_ms=em,unpack_ms=dm,receive_ms=vm,status=p['body']['status'],frame_sha=p['binding']['frame_sha'],bridge_sha=sha(raw),compact_sha=sha(compact)))
  if example and n==16:Path('example.proposal.json').write_bytes(raw);Path('example.proposal.compact.json').write_bytes(compact)
 if example:
  q=_probe(key('held-0')).wire();raw=issue_read(b,q);Path('example.read.json').write_bytes(raw)
 return dict(kind=kind,seed=seed,rows=rows,blue=errors,scaling=bytes_rows,epoch=epoch_trial(kind,branch_seed))
if __name__=='__main__':
 stage=sys.argv[1];cohort=DEV if stage=='dev' else HELD if stage=='held' else None;assert cohort is not None
 if stage=='held':
  for line in Path('CODE_SHA256').read_text().splitlines():h,f=line.split();assert sha256(Path(f).read_bytes()).hexdigest()==h
 results=[]
 for i,(kind,seed) in enumerate(cohort):
  x=run(kind,seed,(BRANCH_DEV if stage=='dev' else BRANCH_HELD)[i],example=stage=='held' and i==0);results.append(x);print(kind,seed,'read',len(x['rows']),'scaling',[(r['routes'],r['bridge_bytes'],r['compact_bytes']) for r in x['scaling']],'sameM/directory',x['epoch']['same_M'],x['epoch']['same_directory'],flush=True)
 Path(stage+'.json').write_text(json.dumps(results,indent=2,sort_keys=True))
