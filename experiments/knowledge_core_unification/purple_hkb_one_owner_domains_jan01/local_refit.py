"""Fresh learned single-owner numerical revision, actual held truth separated."""
import json
from pathlib import Path
from time import perf_counter
from collections import Counter
import numpy as np
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request,field
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,PersistentAtlas,CodecPolicy
from ..purple_hkb_fast_tape_jan01.law import train
from ..purple_hkb_same_owner_tape_jan01.observer import Observer
from ..purple_hkb_packed_domains_jan01.domains import DOMAINS,slot,operator
from ..purple_hkb_long_lifecycle_jan01.bench import revise
from ..purple_compact_sole_jan01.gate import CompactGate
from .gate import OneOwnerDomains
from .batch import issue,verify

def timed(fn):
 t=perf_counter();r=fn();return r,(perf_counter()-t)*1e3
def run(seed,mode,local_first):
 w=World(seed);w.install(w.calibration,w.fit,(0,1,2),'fit');w.install(w.calibration,w.cal,(0,1,2),'cal')
 o=w.calibration;PersistentAtlas.attach(o);b=PersistentCompactGate(o,CodecPolicy(tuple(sorted(SCHEMA)),seed,representation='flat',locality='direct'),100000000);obs=Observer(b)
 _,_,chosen,_,_=train(obs.tape,seed,features=(8,));law=chosen.get(8)
 if law is None or law.spec.family!='tt':return dict(seed=seed,admitted=False,reason='initial TT not qualified')
 d=OneOwnerDomains(obs,law);i=0
 if i not in d.active():return dict(seed=seed,admitted=False,reason='predeclared domain unqualified',active=d.active())
 samples=[s for j in d.active() for s in [x for x in w.held if slot(x.cell)==j][:3]]
 w.install(w.prefix,samples,(0,1),'held-prefix');w.install(w.truth,samples,(2,),'held-truth')
 q=CompactGate(w.prefix,CodecPolicy(tuple(sorted(SCHEMA)),seed,representation='flat',locality='direct'),100000000)
 qs=tuple((request(s),8)for s in samples);rows=[];rev={};held_rev={}
 def read(label):
  raw,ms=timed(lambda:issue(q,qs,d));assert verify(raw,q,qs,d);z=json.loads(raw);cats={}
  for k,s in enumerate(samples):
   name='inside'if slot(s.cell)==i else'outside';a=cats.setdefault(name,dict(statuses=Counter(),near=0,max_error=0.));r=z['results'][k]['result'];a['statuses'][r['status']]+=1
   if r['status']=='hypothesis':
    e=float(np.max(np.abs(np.asarray(r['weights'])-field(factual(w.truth,_probe(request(s).target)))[8][1])));a['near']+=e<1e-6;a['max_error']=max(a['max_error'],e)
  rows.append(dict(label=label,read_ms=ms,categories=cats,active=d.active(),pending=d.pending,domain_heap=d.size(),operators={str(j):operator(d.state.model,j).hex()for j in d.active()},source_epoch=o._atlas.epoch,source_directory=b._state()[2]))
  return cats
 base=read('initial');assert base['inside']['near']==3 and base['outside']['near']==len(samples)-3
 protected={j:(d.state.handles[j],operator(d.state.model,j))for j in d.active()if j!=i};old=d.state.handles[i]
 for label,m in (('new-local-structure',mode),('source-original-ABA','original')):
  olddata=old;ops=revise(w,w.fit+w.cal,DOMAINS[i],m,rev);changes=[];t=perf_counter()
  for a in range(0,len(ops),60):
   z=d.transact(tuple(ops[a:a+60]));assert z['domain_state']=='current'and z['invalidated_domains']==(i,);changes.append(z)
  source_ms=(perf_counter()-t)*1e3
  assert d.state.handles[i] is None and (olddata is None or not olddata.current())
  for j,(h,proof)in protected.items():assert d.state.handles[j]is h and h.current()and operator(d.state.model,j)==proof
  # Updating independent held-truth owner is only evaluator, not part of
  # training/tape, and occurs after actual source revision. No held selection.
  held=revise(w,samples,DOMAINS[i],m,held_rev,held=True)
  for op in held:w.truth.write(op.packet,expected_prior=op.expected_prior)
  before=read(label+'-stale');assert before['inside']['statuses'].get('hypothesis',0)==0
  cm,ct=timed(d.confirm)
  if i not in d.active():upd,ut=timed(lambda:d.update(DOMAINS[i],seed,local_first=local_first))
  else:upd,ut=None,None
  after=read(label+'-qualified');rows[-1].update(source_ops=len(ops),source_ms=source_ms,changes=changes,confirmation=cm,confirmation_ms=ct,refit=upd,refit_ms=ut)
  assert after['outside']['near']==len(samples)-3
  for j,(h,proof)in protected.items():assert d.state.handles[j]is h and h.current()and operator(d.state.model,j)==proof
  old=d.state.handles[i]
 return dict(seed=seed,mode=mode,policy='local-first'if local_first else'strong-full',admitted=True,actual_fit=law.fit_count,actual_cal=law.cal_count,held=len(samples),rows=rows)
if __name__=='__main__':
 out=[];p=Path(__file__).with_name('local_refit_results.json')
 for seed,mode in ((278531,.52),(278533,'random')):
  for local in (False,True):
   r=run(seed,mode,local);out.append(r);p.write_text(json.dumps(out,indent=2)+'\n');print(seed,local,[(x['label'],x['categories'],x['domain_heap'])for x in r.get('rows',())],flush=True)
  a,b=out[-2:];assert a['admitted']==b['admitted']
  if a['admitted']:
   for x,y in zip(a['rows'],b['rows'],strict=True):assert (x['label'],x['categories'],x['operators'],x['source_epoch'],x['source_directory'])==(y['label'],y['categories'],y['operators'],y['source_epoch'],y['source_directory'])
