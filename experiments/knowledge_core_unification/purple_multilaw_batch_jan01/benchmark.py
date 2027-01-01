"""Atomic mixed-feature batch vs strongest separate cached and full verifiers."""
from pathlib import Path
from time import perf_counter
from dataclasses import replace
from collections import Counter
import json,sys,resource,random,tracemalloc,gc
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request
from ..purple_hkb_fast_tape_jan01.law import rebind
from ..purple_hkb_delta_issuance_jan01.issuance import Revoke
from ..purple_compact_sole_jan01.heap_probe import retained
from ..purple_shared_law_jan01.benchmark import Arm,MODES,prefix_ops,target_ops
from ..purple_shared_law_jan01.adversary import full_fit
from ..purple_shared_law_jan01.exchange import issue as baseline,verify as full_verify,binding,_keys
from ..purple_shared_law_cache_jan01.cache import MetadataCache
from ..purple_shared_law_cache_jan01.exchange import issue as single,verify as single_verify
from .exchange import issue,split,verify
P=Path(__file__).parent
PANELS=((25019,224,80,16,'known-qualified engineering fixture'),(25211,320,96,16,'fresh independent source world'))
def timed(fn):t=perf_counter();x=fn();return x,(perf_counter()-t)*1e3
def grouped(q):return {f:tuple(x for x in q if x[1]==f)for f in sorted({f for _,f in q})}
def structure(x,q):
 i=x.g.issued;keys=tuple(dict.fromkeys(k for r,f in q for k in _keys(r)));return dict(keys=len(keys),pages=len({i.memory._index[k]for k in keys if k in i.memory._index})if i.current()else 0,calls=int(i.current()))
def run(seed,fit,cal,held,kind):
 w=World(seed);samples=w.held[:held];o=KnowledgeBody('multilaw-'+str(seed),[i for s in w.fit[:fit+1]+w.cal[:cal]+samples for i in s.ids],SCHEMA,deep_limit=2048)
 w.install(o,w.fit[:fit],(0,1,2),'fit');w.install(o,w.cal[:cal],(0,1,2),'cal');raw=o.dumps();del o
 arms={}
 for m in MODES:arms[m]=Arm(m,raw,seed);print(seed,'built',m,flush=True)
 a=arms['stock_flat'];fitting=a.fit(seed,(8,17));print(seed,'trained',fitting['admitted'],flush=True)
 if not a.laws:return dict(seed=seed,kind=kind,status='no_qualified_law',fitting=fitting)
 for m,x in arms.items():
  if m!='stock_flat':x.qualify_same(a)
 caches={m:MetadataCache(x.a,512<<10)for m,x in arms.items()};rng=random.Random(seed);stages=[];updates=[]
 def lawmap(x,q):return {f:x.laws.get(f)for f in grouped(q)}
 def qset(n,features=(8,17)):return tuple((request(s),f)for s in samples[:n]for f in features)
 def measure(x,c,q,perf):
  gs=grouped(q);laws=lawmap(x,q);funcs={'single_cached':lambda:{f:single(c,laws[f],z)for f,z in gs.items()},'mixed':lambda:issue(c,laws,q),'full_separate':lambda:{f:baseline(x.a,laws[f],z)for f,z in gs.items()}};outs={};ts={};vs={};order=rng.sample(list(funcs),len(funcs))
  for p in order:outs[p],ts[p]=timed(funcs[p])
  raw,stats=outs['mixed'];parts=split(raw);assert parts==outs['single_cached']==outs['full_separate'],'mixed changed exact component wire'
  for p in rng.sample(order,len(order)):
   if p=='mixed':fn=lambda:verify(raw,c,laws,q)
   elif p=='single_cached':fn=lambda:all(single_verify(parts[f],c,laws[f],z)for f,z in gs.items())
   else:fn=lambda:all(full_verify(parts[f],x.a,laws[f],z)for f,z in gs.items())
   ok,vs[p]=timed(fn);assert ok
  st=[structure(x,z)for z in gs.values()];separate=dict(keys=sum(s['keys']for s in st),pages=sum(s['pages']for s in st),calls=sum(s['calls']for s in st));assert stats['unique_source_keys']<=separate['keys']and stats['numeric_page_groups']<=separate['pages']
  z=json.loads(raw);return dict(n=len(q),features=list(gs),issue_ms=ts,verify_ms=vs,mixed_wire=len(raw),separate_wire=sum(map(len,parts.values())),separate_geometry=separate,mixed_geometry=stats,status={str(f):dict(Counter(r['result']['status']for r in json.loads(parts[f])['results']))for f in gs},component_sha={str(f):__import__('hashlib').sha256(v).hexdigest()for f,v in parts.items()})
 def stage(name,perf=False,features=(8,17)):
  rows={}
  for m in rng.sample(list(MODES),len(MODES)):
   x=arms[m];c=caches[m];obs=[]
   for n in ((1,4,held)if perf else(held,)):
    for _ in range(2 if perf else 1):obs.append(measure(x,c,qset(n,features),perf))
   rows[m]=dict(queries=obs,allocation=c.accounting(),heap=retained(x.g,x.a,x.laws,c),wire=x.g.allocation()['combined'],rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  print(seed,name,{m:rows[m]['queries'][-1]['status']for m in MODES},flush=True);stages.append(dict(phase=name,arms=rows));return rows
 def tx(name,fn):
  rows={}
  for m,x in arms.items():
   batch=fn(x);n=len(x.owner._journal);change,ms=timed(lambda:caches[m].transact(batch));assert change.status=='source_and_memory_current'and len(x.owner._journal)-n==len(batch);rows[m]=dict(ms=ms,writes=len(batch),binding=binding(x.g),cache=caches[m].accounting())
  assert all(({k:v for k,v in x['binding'].items()if k!='generation'}=={k:v for k,v in rows['stock_flat']['binding'].items()if k!='generation'})for x in rows.values());updates.append(dict(phase=name,arms=rows))
 stage('pre_prefix');old={m:dict(x.laws)for m,x in arms.items()};pops=tuple(op for s in samples for op in prefix_ops(s))
 for i in range(0,len(pops),60):tx('postfit_prefix',lambda x,i=i:pops[i:i+60])
 assert all(l.current()for x in arms.values()for l in x.laws.values());stage('postfit_prefix',True)
 # Peak Python allocations of one warm 32-query frame on same owner. Both
 # paths retain only their returned frame, not source copies/results cache.
 peaks={}
 for m,x in arms.items():
  c=caches[m];q=qset(held);gs=grouped(q);laws=lawmap(x,q);peaks[m]={}
  for label,fn in [('mixed',lambda:issue(c,laws,q)[0]),('single_cached',lambda:{f:single(c,laws[f],z)for f,z in gs.items()})]:
   gc.collect();tracemalloc.start();base=tracemalloc.get_traced_memory()[0];v=fn();cur,peak=tracemalloc.get_traced_memory();tracemalloc.stop();peaks[m][label]=dict(peak_delta=peak-base,retained_delta=cur-base);del v
 # Actual feature-local source change preserves unrelated law scope, never
 # combines stale uncertainty. Feature8 prior semantic rebind prohibited.
 z=w.fit[fit];z=replace(z,states=tuple({8:p[8]}for p in z.states));tx('feature8_only_nonheld',lambda x:full_fit(z))
 for m,x in arms.items():
  if 8 in old[m]:assert not old[m][8].current()
  if 17 in old[m]:assert old[m][17].current()
 stage('feature8_changed');
 # Actual observed target direct fields win per feature. Missing model for
 # feature27 is explicitly allowed but cannot generate a hypothesis.
 s=samples[0];tx('target_acquire',lambda x:target_ops(s));stage('acquired',features=(8,17,27))
 p8=np.array(s.states[2][8]);p17=np.array(s.states[2][17]);v=dict(s.states[3]);v[8]=tuple(map(float,.8*p8+.2*np.roll(p8,1)));v[17]=tuple(map(float,.7*p17+.3*np.roll(p17,1)));tx('target_revision',lambda x:target_ops(s,1,0,v));stage('revised')
 tx('target_revoke',lambda x:tuple(Revoke(_receipt(p))for p,r in x.owner._active.values()if r.event==s.tag+'-event-2'));stage('revoked')
 for m,x in arms.items():
  if 17 in old[m]:x.laws[17]=rebind(old[m][17]);assert x.laws[17].current()
 stage('unaffected_law_rebind',True)
 # Different observed feature coverage at same actual source target. Feature
 # 17 observed; absent feature8 must not be inferred over acquired target.
 t=samples[1];tx('partial_target',lambda x:target_ops(t,states={17:t.states[3][17]}));rows=stage('partial_observed_target');
 for m,x in arms.items():
  q=tuple((request(t),f)for f in (8,17));raw,_=issue(caches[m],lawmap(x,q),q);z=json.loads(raw)['results'];assert z[0]['result']['status']=='revoked_disputed_or_unknown_exception'and z[1]['result']['status']=='observed_fact'and z[0]['result']['weights']is None
 # Atomic batch vs old stale envelope after source change. No missing law
 # or feature can borrow another's proof. Independent full component check.
 for m,x in arms.items():
  c=caches[m];q=qset(2,(8,17,27,35));l=lawmap(x,q);raw,stats=issue(c,l,q);parts=split(raw);assert all(parts[f]==baseline(x.a,l[f],z)for f,z in grouped(q).items())
 return dict(seed=seed,fit=fit,cal=cal,held=held,kind=kind,status='complete',fitting=fitting,stages=stages,updates=updates,peak_query_allocations=peaks)
if __name__=='__main__':
 seed,fit,cal,held=map(int,sys.argv[1:5]);kind=sys.argv[5]if len(sys.argv)>5 else'fresh independent';x=run(seed,fit,cal,held,kind);(P/f'result_{seed}.json').write_text(json.dumps(x,indent=2)+'\n');print('done',seed,x['status'],flush=True)
