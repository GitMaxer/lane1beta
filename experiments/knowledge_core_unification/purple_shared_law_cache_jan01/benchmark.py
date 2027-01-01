"""Matched strong full grouped metadata verification vs bounded cache on the SAME owner/M."""
from pathlib import Path
from time import perf_counter
from dataclasses import replace
from collections import Counter
import json,sys,resource,random
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request
from ..purple_hkb_fast_tape_jan01.fixture import revision
from ..purple_hkb_fast_tape_jan01.law import rebind
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_compact_sole_jan01.heap_probe import retained
from ..purple_shared_law_jan01.benchmark import Arm,MODES,prefix_ops,target_ops
from ..purple_shared_law_jan01.adversary import full_fit
from ..purple_shared_law_jan01.exchange import issue as baseline,verify as full_verify,scope as full_scope,binding
from .cache import MetadataCache,pin
from .exchange import issue,verify
P=Path(__file__).parent
HELD=((25111,160,64,16),(25113,160,64,16))
def timed(fn):t=perf_counter();x=fn();return x,(perf_counter()-t)*1e3

def run(seed,fit,cal,held):
 w=World(seed);samples=w.held[:held];o=KnowledgeBody('cache-law-'+str(seed),[i for s in w.fit[:fit+3]+w.cal[:cal]+samples for i in s.ids],SCHEMA,deep_limit=2048)
 w.install(o,w.fit[:fit],(0,1,2),'fit');w.install(o,w.cal[:cal],(0,1,2),'cal');raw=o.dumps();del o
 arms={}
 for m in MODES:arms[m]=Arm(m,raw,seed);print(seed,'built',m,flush=True)
 a=arms['stock_flat'];fitting=a.fit(seed,(8,17));print(seed,'trained',fitting['admitted'],flush=True)
 if 17 not in a.laws:return dict(seed=seed,status='unqualified',fitting=fitting)
 for m,x in arms.items():
  if m!='stock_flat':x.qualify_same(a)
 caches={m:MetadataCache(x.a,512<<10)for m,x in arms.items()};feat=17;qs=tuple((request(s),feat)for s in samples);stages=[];rng=random.Random(seed)
 def parity(name,perf=False):
  rows={}
  for m in rng.sample(list(MODES),len(MODES)):
   x=arms[m];c=caches[m];law=x.laws.get(feat);data=[]
   # 1/4/16 query batches, matched interleaved cold/warm and independently
   # recomputed baseline exact bytes. No result or numeric value caching.
   sizes=(1,4,held)if perf else(held,);reps=2 if perf else 1
   for n in sizes:
    q=qs[:n]
    for _ in range(reps):
     order=['full','cache'];rng.shuffle(order);wires={};times={};ver={}
     for path in order:
      fn=(lambda:baseline(x.a,law,q))if path=='full'else(lambda:issue(c,law,q));wires[path],times[path]=timed(fn)
     assert wires['full']==wires['cache'],'cache changed exact frame'
     for path in rng.sample(order,len(order)):
      fn=(lambda:full_verify(wires['full'],x.a,law,q))if path=='full'else(lambda:verify(wires['cache'],c,law,q));ok,ver[path]=timed(fn);assert ok
     data.append(dict(n=n,issue_ms=times,verify_ms=ver,bytes=len(wires['full']),status=dict(Counter(r['result']['status']for r in json.loads(wires['full'])['results']))))
   # Extra feature scope cache admitted if actual existing law qualified;
   # same owner, actual independent prefix fields, same exact full wire.
   other=None
   if 8 in x.laws:
    q8=tuple((request(s),8)for s in samples[:4]);l=x.laws[8];z=issue(c,l,q8);assert z==baseline(x.a,l,q8);other=dict(status=dict(Counter(r['result']['status']for r in json.loads(z)['results'])),current=l.current())
   h0=retained(x.g,x.a,x.laws);h1=retained(x.g,x.a,x.laws,c);alloc=c.accounting();assert alloc['metadata_heap']<=alloc['budget']and h1['model_bytes']<=64<<20
   rows[m]=dict(queries=data,extra_feature=other,cache=alloc,retained_baseline=h0,retained_cached=h1,combined_wire=x.g.allocation()['combined'],rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  print(seed,name,{m:rows[m]['queries'][-1]['status']for m in MODES},flush=True);stages.append(dict(phase=name,arms=rows));return rows
 def tx(name,fn):
  rows={}
  for m,x in arms.items():
   c=caches[m];ops=fn(x);n=len(x.owner._journal);change,ms=timed(lambda:c.transact(ops));assert change.status=='source_and_memory_current'and len(x.owner._journal)-n==len(ops)and c.refresh=='incremental';rows[m]=dict(ms=ms,writes=len(ops),source=binding(x.g),cache=c.accounting())
  assert all(({k:v for k,v in x['source'].items()if k!='generation'}=={k:v for k,v in rows['stock_flat']['source'].items()if k!='generation'})for x in rows.values());return dict(phase=name,arms=rows)
 updates=[];parity('cold_pre_prefix');old_laws={m:x.laws[feat]for m,x in arms.items()};old_pins={m:c.scopes[feat].pin for m,c in caches.items()};pops=tuple(op for s in samples for op in prefix_ops(s))
 for i in range(0,len(pops),60):updates.append(tx('postfit_prefix',lambda x,i=i:pops[i:i+60]))
 assert all(x.laws[feat].current()and caches[m].scopes[feat].pin==old_pins[m]for m,x in arms.items());r=parity('warm_postfit_prefix',True);assert all(r[m]['queries'][-1]['status']=={'hypothesis':held}for m in MODES)
 # Actual nonheld fit chain with only feature8; unaffected feature17 root
 # scope remains same immutable proof; changed feature8 is retired.
 z=w.fit[fit];z=replace(z,states=tuple({8:p[8]}for p in z.states));updates.append(tx('feature8_only_nonheld',lambda x:full_fit(z)));assert all(x.laws[feat].current()and caches[m].scopes[feat].pin==old_pins[m]for m,x in arms.items())
 for m,x in arms.items():
  if 8 in x.laws:assert not x.laws[8].current()and 8 not in caches[m].scopes
 parity('feature_scope_locality')
 # Actual observed target acquisition then correction and revoke; old law
 # stale, source proof/cache epoch changes, tombstone cannot be removed.
 s=samples[0];updates.append(tx('acquisition',lambda x:target_ops(s)));parity('acquisition_stale');assert all(not x.laws[feat].current()and feat not in caches[m].scopes for m,x in arms.items())
 p=np.array(s.states[2][feat]);z=dict(s.states[3]);z[feat]=tuple(map(float,.8*p+.2*np.roll(p,1)));updates.append(tx('revision',lambda x:target_ops(s,1,0,z)));parity('revision_observed')
 updates.append(tx('revoke',lambda x:tuple(Revoke(_receipt(p))for p,r in x.owner._active.values()if r.event==s.tag+'-event-2')));parity('revoked_stale')
 for m,x in arms.items():x.laws[feat]=rebind(old_laws[m]);assert x.laws[feat].current()
 parity('explicit_rebind',True)
 # Source-only same-CAS target write+revoke transient: derive independently
 # exact closure, cache adds permanent history barrier despite final absence.
 s1=samples[1];writes=target_ops(s1)
 def aba(x):
  tmp=KnowledgeBody.loads(x.owner.dumps())
  for op in writes:tmp.write(op.packet,expected_prior=op.expected_prior)
  return writes+tuple(Revoke(_receipt(p))for p,r in tmp._active.values()if r.event==s1.tag+'-event-2')
 # Source temporary clone only constructs exact revoke fixture, never part of
 # operational cache source replay or model fit.
 updates.append(tx('transient_aba',aba));r=parity('aba');assert all(r[m]['queries'][-1]['status'].get('revoked_disputed_or_unknown_exception',0)==2 for m in MODES)
 # Actual same-CAS transient competitor touching an existing trained
 # chart: final feature values and receipt roots equal, but forced ABA
 # version invalidates old capability and scope. No stale cache revival.
 t0=w.fit[0];before={m:x.obs.tape.roots_for(feat)for m,x in arms.items()};prior_laws={m:x.laws[feat]for m,x in arms.items()}
 bb=tuple(Write(paired('cache-trained-aba','fit-'+z,t0.partition,t0.ids[2],t0.target_pred,t0.ids[3],t0.states[2],t0.states[3],place=('lab',t0.context,t0.time)),None)for z in ('red','blue'))
 def trained_aba(x):
  tmp=KnowledgeBody.loads(x.owner.dumps())
  for op in bb:tmp.write(op.packet,expected_prior=op.expected_prior)
  return bb+tuple(Revoke(_receipt(p))for p,r in tmp._active.values()if r.event=='cache-trained-aba')
 updates.append(tx('trained_aba',trained_aba))
 for m,x in arms.items():
  after=x.obs.tape.roots_for(feat);assert after[:2]==before[m][:2]and after[2]>before[m][2] and not prior_laws[m].current() and feat not in caches[m].scopes
 parity('trained_aba_stale')
 for m,x in arms.items():x.laws[feat]=rebind(prior_laws[m]);assert x.laws[feat].current()
 parity('trained_aba_rebind')
 # Explicit receipt-equivalent source revision impacts proof, not semantics.
 olds={m:x.laws[feat]for m,x in arms.items()};updates.append(tx('receipt_revision',lambda x:tuple(revision(w.fit[0],1,0,.2,restore=True))));assert all(not olds[m].current()for m in MODES)
 for m,x in arms.items():x.laws[feat]=rebind(olds[m]);assert x.laws[feat].current()
 parity('receipt_rebind')
 # Missed source operation bypasses cache wrapper; next query must cold
 # reconstruct exact source history and scope, never use stale cache.
 orphan=w.fit[fit+1];o1=prefix_ops(orphan)
 for m,x in arms.items():x.update(o1)
 parity('missed_transition');assert all(c.stats.get('missed_transition',0)>=1 for c in caches.values())
 # Forged actual transition with omitted events, exact same journal state.
 # Deliberately invoke independent cache advance after real owner update.
 orphan2=w.fit[fit+2];o2=prefix_ops(orphan2)
 for m,x in arms.items():
  c=caches[m];prior=x.owner._atlas._state;x.update(o2);real=x.g.transition;x.g.transition=replace(real,events=());assert x.g.transition.current();assert not c.advance(prior,x.g.transition)and c.current_pin is None;x.g.transition=real
 parity('forged_transition_refused');assert all(c.stats.get('transition_refused',0)>=1 for c in caches.values())
 # Metadata cache corruption itself must rebuild, not suppress tombstones.
 for c in caches.values():c.history=replace(c.history,targets=frozenset());assert c.current_pin is not None
 parity('history_corruption');assert all(c.stats.get('history_corruption',0)>=1 for c in caches.values())
 # Corrupt source-derived scope or cached canonical journal SHA: exact
 # checksums trigger rebuild, never hide actual competing training scope.
 for c in caches.values():
  q=c.scopes[feat];c.scopes[feat]=replace(q,entities=frozenset())
 parity('scope_corruption')
 for c in caches.values():c.journal_sha='0'*64
 parity('journal_sha_corruption');assert all(c.stats.get('history_corruption',0)>=2 for c in caches.values())
 # Additional cap control (zero / tiny) explicit uncached full verifier.
 caps={}
 for m,x in arms.items():
  expected=baseline(x.a,x.laws[feat],qs[:1]);caps[m]={}
  for budget in (0,512):
   c=MetadataCache(x.a,budget);actual=issue(c,x.laws[feat],qs[:1]);assert actual==expected and c.current_pin is None and not c.scopes;caps[m][str(budget)]=c.accounting()
 return dict(seed=seed,fit=fit,cal=cal,held=held,status='complete',fitting=fitting,stages=stages,updates=updates,caps=caps)
if __name__=='__main__':
 seed,fit,cal,held=map(int,sys.argv[1:]);x=run(seed,fit,cal,held);(P/f'result_{seed}.json').write_text(json.dumps(x,indent=2)+'\n');print('done',seed,x['status'],flush=True)
