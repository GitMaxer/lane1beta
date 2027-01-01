"""One actual source owner vs full cold tape and duplicated source/tape owner.
Same authored fit/cal receipts. No held/target labels used for source writes.
"""
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import json,resource
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,FEATURES
from ..purple_hkb_fast_tape_jan01.fixture import ops,revision,LEAK_IDS
from ..purple_hkb_fast_tape_jan01.gate import TapeGate
from ..purple_hkb_fast_tape_jan01.tape import Tape
from ..purple_hkb_fast_tape_jan01.law import train,rebind
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,PersistentAtlas,CodecPolicy
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .observer import Observer
CASES=((20821,64,32,'compact'),(20827,128,128,'flat'))
def eq(a,b):
 assert a.global_proof()==b.global_proof()
 assert all(a.roots_for(f)[:2]==b.roots_for(f)[:2]for f in FEATURES)
 for f in FEATURES:
  x,g=a.arrays(f);y,h=b.arrays(f);assert g==h
  for part in ('fit','validate'):assert np.array_equal(x[part][0],y[part][0])and np.array_equal(x[part][1],y[part][1])

def run(seed,fit,cal,rep):
 w=World(seed);anchors=[i for s in w.fit+w.cal for i in s.ids]+list(LEAK_IDS);o=KnowledgeBody(w.calibration._owner.namespace,anchors,SCHEMA,deep_limit=2048);w.install(o,w.fit[:fit],(0,1,2),'fit');w.install(o,w.cal[:cal],(0,1,2),'cal')
 duplicate=KnowledgeBody.loads(o.dumps());t=perf_counter();PersistentAtlas.attach(o);b=PersistentCompactGate(o,CodecPolicy(tuple(sorted(SCHEMA)),seed,representation=rep,locality='context'if rep=='compact'else'direct',column_cache_budget=1<<20,decision_cache_budget=1<<19),100000000);source_m_boot=(perf_counter()-t)*1e3;t=perf_counter();obs=Observer(b);tape_boot=(perf_counter()-t)*1e3;t=perf_counter();PersistentAtlas.attach(duplicate);twin=TapeGate(duplicate);twin_boot=(perf_counter()-t)*1e3;assert obs.status().law_ready;eq(obs.tape,twin.tape)
 t=perf_counter();law_set,metrics,chosen,_,_=train(obs.tape,seed,features=(17,));law_ms=(perf_counter()-t)*1e3;law=chosen.get(17);law_initial=law is not None
 rows=[];s0=w.fit[0];s1=w.fit[1]
 for phase in ('unrelated','acquire','revision','revoke','restore','aba','wide_acquire','wide_revoke'):
  if phase=='unrelated':batch=tuple(Write(paired('orphan-fit','fit-'+g,'fit',LEAK_IDS[0],s0.target_pred,LEAK_IDS[1],s0.states[2],s0.states[3],place=('lab',s0.context,999)),None)for g in ('red','blue'))
  elif phase=='acquire':batch=tuple(ops([w.fit[fit]]))
  elif phase=='revision':batch=tuple(revision(s0,1,0,.2))
  elif phase=='revoke':batch=tuple(Revoke(_receipt(o._active[s1.tag+'-event-2.fit-'+g][0]))for g in ('red','blue'))
  elif phase=='restore':batch=tuple(revision(s1,1,0,.3,restore=True))
  elif phase=='aba':
   bb=tuple(Write(paired('transient','fit-'+g,'fit',s0.ids[2],s0.target_pred,s0.ids[3],s0.states[2],s0.states[3],place=('lab',s0.context,s0.time)),None)for g in ('red','blue'));tmp=KnowledgeBody.loads(o.dumps())
   for op in bb:tmp.write(op.packet,expected_prior=op.expected_prior)
   batch=bb+tuple(Revoke(_receipt(tmp._active['transient.fit-'+g][0]))for g in ('red','blue'))
  elif phase=='wide_acquire':batch=tuple(ops(w.fit[fit+1:fit+9]))
  else:batch=tuple(Revoke(_receipt(o._active[w.fit[i].tag+'-event-2.fit-'+g][0]))for i in range(8,20)for g in ('red','blue'))
  t=perf_counter();change=b.write(batch);m_ms=(perf_counter()-t)*1e3;assert change.status=='source_and_memory_current';t=perf_counter();status=obs.sync();incremental_ms=(perf_counter()-t)*1e3;assert status.law_ready
  t=perf_counter();cold=Tape(o,b.guard);cold_ms=(perf_counter()-t)*1e3;assert obs.tape.exact(cold);eq(obs.tape,cold);del cold
  t=perf_counter();tw=twin.transact(batch);twin_ms=(perf_counter()-t)*1e3;assert duplicate.dumps()==o.dumps();eq(obs.tape,twin.tape)
  old_law_current=None if law is None else law.current();rebound=None
  if law is not None:
   if phase=='unrelated':assert law.current() and obs.law_ready(law)
   if not law.current()and obs.tape.roots_for(17)[0]==law.semantic:
    new=rebind(law);rebound=new.spec is law.spec;assert rebound and new.current();law=new
  rows.append(dict(phase=phase,operations=len(batch),source_m_ms=m_ms,incremental_tape_ms=incremental_ms,cold_tape_ms=cold_ms,duplicate_tape_source_ms=twin_ms,combined_derived_heap=heap((b,obs)),duplicate_owner_heap=heap((b,twin)),atlas_epoch=o._atlas.epoch,m_generation=b.issued.generation,source_directory=b._state()[2],tape_proof=obs.tape.global_proof(),feature_roots=[(f,*(v.hex()if isinstance(v,bytes)else v for v in obs.tape.roots_for(f)))for f in FEATURES],affected_targets=status.affected_targets,forced_aba_features=status.forced_aba_features,old_law_current=old_law_current,rebound_same_spec=rebound,all_exact=True))
 return dict(seed=seed,fit=fit,cal=cal,rep=rep,source_m_boot_ms=source_m_boot,tape_boot_ms=tape_boot,duplicate_tape_boot_ms=twin_boot,law_initial_admitted=law_initial,law_train_ms=law_ms,hwm_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,rows=rows)
if __name__=='__main__':
 out=[];p=Path(__file__).with_name('results.json')
 for args in CASES:
  r=run(*args);out.append(r);p.write_text(json.dumps(out,indent=2)+'\n');print(*args,'exact',len(r['rows']),flush=True)
