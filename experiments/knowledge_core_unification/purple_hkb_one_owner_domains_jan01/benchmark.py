"""Fresh learned TT per owner; no oracle or held value during coefficient fit."""
from pathlib import Path
from dataclasses import asdict
import json
from time import perf_counter
from collections import Counter
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request,field
from ..purple_hkb_deep_law_jan01.law import HistoryIndex
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,PersistentAtlas,CodecPolicy
from ..purple_hkb_fast_tape_jan01.gate import TapeGate
from ..purple_hkb_fast_tape_jan01.law import train,admit
from ..purple_hkb_fast_tape_jan01.fixture import revision
from ..purple_hkb_same_owner_tape_jan01.observer import Observer
from ..purple_hkb_same_owner_tape_jan01.benchmark import eq
from ..purple_hkb_packed_domains_jan01.domains import DomainGate,DOMAINS,slot,stamps
from ..purple_hkb_packed_domains_jan01.read import predict
from ..purple_hkb_patch_bank_jan01.bank import heap
from ..purple_hkb_law_exchange_jan01.exchange import _IssuedM
from ..purple_compact_sole_jan01.gate import CompactGate
from .gate import OneOwnerDomains
from .test_gate import aba_ops
from .batch import issue,verify

def timing(fn):
 t=perf_counter();r=fn();return r,(perf_counter()-t)*1e3
def run(seed):
 w=World(seed);w.install(w.calibration,w.fit,(0,1,2),'fit');w.install(w.calibration,w.cal,(0,1,2),'cal')
 o=w.calibration;clone=KnowledgeBody.loads(o.dumps());PersistentAtlas.attach(o)
 b,boot=timing(lambda:PersistentCompactGate(o,CodecPolicy(tuple(sorted(SCHEMA)),seed,representation='flat',locality='direct'),100000000));ob,ot=timing(lambda:Observer(b))
 _,metrics,chosen,_,_=train(ob.tape,seed,features=(8,));law=chosen.get(8)
 if law is None or law.spec.family!='tt':return dict(seed=seed,admitted=False,reason='actual source qualification failed')
 d=OneOwnerDomains(ob,law);PersistentAtlas.attach(clone);twin,tw_boot=timing(lambda:TapeGate(clone))
 eq(ob.tape,twin.tape);dup=admit(twin.tape,8,law.spec,law.cal_mae,law.cal_max,law.fit_count,law.cal_count,law.groups,law.support)
 control=DomainGate(twin,dup);assert d.active()==control.active();active=d.active()
 # Held samples chosen by domain only (not model outcome); actual truth is
 # independently installed only after locked training and both capabilities.
 samples=[next(s for s in w.held if slot(s.cell)==i)for i in active]
 w.install(w.prefix,samples,(0,1),'held-prefix');w.install(w.truth,samples,(2,),'held-truth')
 q=CompactGate(w.prefix,CodecPolicy(tuple(sorted(SCHEMA)),seed,representation='flat',locality='direct'),100000000)
 m=_IssuedM(q);h=HistoryIndex.issue(q.owner)
 def panel(g):
  counts=Counter();errors=[];records=[]
  for s in samples:
   r=predict(m,request(s),8,g,h);counts[r.status]+=1;assert not r.execution_permitted;records.append(asdict(r))
   if r.status=='hypothesis':errors.append(float(np.max(np.abs(np.asarray(r.weights)-field(factual(w.truth,_probe(request(s).target)))[8][1]))))
  return dict(statuses=dict(counts),near=sum(x<1e-6 for x in errors),max_error=max(errors)if errors else None),records
 rows=[]
 def capture(phase,source=None,old=None,metrics=None):
  (x,truth),dx=timing(lambda:panel(d));(y,control_rows),dy=timing(lambda:panel(control))
  qs=tuple((request(s),8)for s in samples);raw,bms=timing(lambda:issue(q,qs,d));ok,vms=timing(lambda:verify(raw,q,qs,d));assert ok
  result=json.loads(raw);assert [z['result']for z in result['results']]==json.loads(json.dumps(truth))
  rows.append(dict(phase=phase,one=x,duplicate=y,one_query_ms=dx,batch_issue_ms=bms,batch_verify_ms=vms,batch_wire_bytes=len(raw),batch_exact=len(truth),duplicate_query_ms=dy,one_train_plus_M_plus_tape_heap=heap((b,ob,d)),
       duplicate_extra_owner_heap=heap((b,twin,control)),domain_heap=d.size(),duplicate_domain_heap=control.size(),source=source,old=old,metrics=metrics,active=d.active(),duplicate_active=control.active()))
 capture('initial')
 i=active[0];s=next(s for s in w.fit if slot(s.cell)==i);hi=d.state.handles[i];others={j:h for j,h in enumerate(d.state.handles)if j!=i and h is not None}
 for phase,batch in (('pin_only_revision',tuple(revision(s,1,0,.2,restore=True))),('same_CAS_ABA',None)):
  if batch is None:batch=aba_ops(o,s,'actual-trained-transient')
  before=stamps(ob.tape);r,dt=timing(lambda:d.transact(batch));cr,ct=timing(lambda:control.transact(batch))
  assert o.dumps()==clone.dumps();eq(ob.tape,twin.tape)
  assert d.state.handles[i] is None and not hi.current();assert all(d.state.handles[j] is h and h.current()for j,h in others.items())
  capture(phase,dict(one_ms=dt,duplicate_tape_ms=ct,one=r,duplicate_invalidated=cr['invalidated_domains'],same_stamp=before==stamps(ob.tape)))
  z,zt=timing(d.confirm);assert z['admitted']==(i,)and d.state.handles[i].current() and not hi.current()
  if control.state.handles[i] is None:
   c,ct=timing(lambda:control.update(DOMAINS[i],seed));old=dict(control_update_ms=ct,control_chosen=c['chosen'],control_work=c['work'])
  else:old=dict(control_kept_old_handle=True)
  capture(phase+'_explicit_confirmation',old=old,metrics=dict(one_confirm_ms=zt,work=z['work'],new_admitted=z['admitted']))
  hi=d.state.handles[i]
 return dict(seed=seed,admitted=True,source_train_chains=law.fit_count+law.cal_count,source_train_receipts=(law.fit_count+law.cal_count)*6,law_rank=law.spec.rank,fit=law.fit_count,cal=law.cal_count,boot_M_ms=boot,boot_tape_ms=ot,duplicate_tape_boot_ms=tw_boot,held_samples=len(samples),rows=rows)
if __name__=='__main__':
 out=[];p=Path(__file__).with_name('results.json')
 for seed in (278521,278523):
  r=run(seed);out.append(r);p.write_text(json.dumps(out,indent=2)+'\n');print(seed,[(x['phase'],x['one']['statuses'],x['duplicate']['statuses'])for x in r.get('rows',())],flush=True)
