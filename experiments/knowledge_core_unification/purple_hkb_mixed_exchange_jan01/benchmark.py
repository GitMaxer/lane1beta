"""Fresh learned source families + two independent target/guard owners.
Same actual source/cue across four query storage carriers, per-domain ABA.
"""
from pathlib import Path
from dataclasses import asdict
from collections import Counter
import json
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.hybrid_pages import HybridMemory
from ..hkb.bound_world import paired
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,request,field
from ..purple_hkb_deep_law_jan01.law import HistoryIndex
from ..purple_hkb_fast_tape_jan01.law import rebind
from ..purple_hkb_transfer_prior_jan01.fixture import family,build
from ..purple_hkb_transfer_prior_jan01.prior import learn,issue as issue_prior
from ..purple_hkb_mixed_transfer_jan01.fixture import build_mixed,MAPS
from ..purple_hkb_mixed_transfer_jan01.gate import row_at
from ..purple_hkb_mixed_transfer_jan01.library import make
from ..purple_hkb_mixed_transfer_jan01.read import predict as scalar
from ..purple_hkb_packed_domains_jan01.domains import slot,stamps
from ..purple_hkb_public_interface_jan01.interface import BodyInterface,Write,Revoke
from ..purple_compact_sole_jan01.gate import CompactGate,CodecPolicy
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,PersistentAtlas
from ..purple_hkb_law_exchange_jan01.exchange import _IssuedM
from .authority import AuditedMixedGate
from .test_exchange import to_audited,aba
from .exchange import issue,verify

def timed(fn):
 t=perf_counter();r=fn();return r,(perf_counter()-t)*1e3
def build_prior(seed):
 f=family(seed);bundles=[to_audited(build(seed+j,f,'related','anchor'if j==0 else'validation'))for j in (0,2,6)]
 p,l,report=learn(bundles,seed);return f,bundles,p,l,report['axis']
def query_carriers(b,samples):
 w=b.w;o=KnowledgeBody(w.prefix._owner.namespace,[i for s in samples for i in s.ids],SCHEMA);w.install(o,samples,(0,1),f'w{w.seed}-held-prefix')
 cs={}
 for k in ('raw','flat','compact','persistent'):
  p=KnowledgeBody.loads(o.dumps())
  if k=='raw':cs[k]=BodyInterface(HybridMemory.acquire(p,tuple(SCHEMA),width=512,seed=w.seed),p);continue
  pol=CodecPolicy(tuple(sorted(SCHEMA)),w.seed,representation='flat'if k=='flat'else'compact',locality='direct'if k=='flat'else'context')
  if k=='persistent':PersistentAtlas.attach(p);cs[k]=PersistentCompactGate(p,pol,100000000)
  else:cs[k]=CompactGate(p,pol,100000000)
 return cs
def equivalent(a,b):
 x=dict(a);y=dict(b);wa=x.pop('weights');wb=y.pop('weights');assert x==y,(x,y)
 assert (wa is None)==(wb is None)
 if wa is None:return 0.
 err=float(np.max(np.abs(np.asarray(wa)-wb)));assert err<1e-8;return err
def run_target(seed,mapping,A,B):
 fa,ba,pa,la,_=A;fb,bb,pb,lb,_=B
 b=to_audited(build_mixed(seed,fa,fb,mapping));g=AuditedMixedGate(b.gate,b.guard,make((pa,pb)));model=g.admit();assert len(g.active())==6
 samples=[s for i in range(8)for s in [x for x in b.w.held if slot(x.cell)==i][:2]];qs=tuple((request(s),8)for s in samples);cs=query_carriers(b,samples)
 rows=[];prev=None;last=None
 def panel(phase):
  nonlocal prev,last
  frames={};ms={};vs={};sl={};maxerr=0.
  for k,o in cs.items():
   raw,t=timed(lambda:issue(o,qs,g));ok,v=timed(lambda:verify(raw,o,qs,g));assert ok;frame=json.loads(raw);frames[k]=frame;ms[k]=t;vs[k]=v
   if prev is not None:assert not verify(prev[k],o,qs,g)
   hist=HistoryIndex.issue(o.owner);out,tm=timed(lambda:[asdict(scalar(_IssuedM(o),r,f,g,hist))for r,f in qs]);sl[k]=tm
   for x,y in zip(frame['results'],json.loads(json.dumps(out)),strict=True):maxerr=max(maxerr,equivalent(x['result'],y))
  for k in ('flat','compact','persistent'):
   for x,y in zip(frames['raw']['results'],frames[k]['results'],strict=True):
    maxerr=max(maxerr,equivalent(x['result'],y['result']));assert x['factual']==y['factual']and x['domain_model']==y['domain_model']
  counts={};near=0;worst=0.
  for s,r in zip(samples,frames['raw']['results'],strict=True):
   label=mapping[slot(s.cell)];counts.setdefault(label,Counter());counts[label][r['status']]+=1
   if r['status']=='hypothesis':
    assert all(v[0].startswith(f'w{seed}-held-')for v in r['result']['source_pins'])
    assert r['blue']['ordinal']is None and r['yellow']['token_id']is None and not r['result']['execution_permitted']
    e=float(np.max(np.abs(np.asarray(r['result']['weights'])-field(factual(b.w.truth,_probe(request(s).target)))[8][1])));near+=e<1e-6;worst=max(worst,e)
  rows.append(dict(phase=phase,counts=counts,near=near,held_max=worst,batch_issue_ms=ms,batch_verify_ms=vs,scalar_query_ms=sl,parity_vs_scalar=4*len(qs),parity_vs_raw=3*len(qs),max_numeric=maxerr,active=g.active()))
  prev={k:issue(o,qs,g)for k,o in cs.items()};last=frames
  return frames
 panel('initial')
 for which in ('target','guard'):
  actual=b.gate if which=='target'else b.guard;sample=next(s for s in (b.fit if which=='target'else b.guard_samples)if slot(s.cell)in g.active());i=slot(sample.cell);old=g.state.handles;proof=stamps(actual.tape)
  prefix=f'w{seed}-fit'if which=='target'else f'w{seed}-guard-cal'
  changed,m=g.transact(which,aba(actual.owner,sample,prefix,'fresh-transient-'+which));assert changed==[i]and proof==stamps(actual.tape)
  for j,h in enumerate(old):
   if j!=i and h is not None:assert g.state.handles[j]is h and h.current()
  assert not old[i].current();panel(which+'_same_CAS');g.admit([i]);assert g.state.handles[i].current() and not old[i].current();panel(which+'_requalified')
 # Prior family actual source conflict within one CAS, restores all source
 # semantic and provenance roots, but exact version changes. B remains.
 old=g.state.handles;a=[i for i in g.active()if row_at(g.state.table,i)[1]==0];other=[i for i in g.active()if i not in a];source=ba[0];prior=source.gate.tape.roots_for(8);source.gate.transact(aba(source.gate.owner,source.fit[0],f'w{source.w.seed}-fit',f'fresh-prior-{seed}'))
 assert source.gate.tape.roots_for(8)[:2]==prior[:2] and source.gate.tape.roots_for(8)[2]>prior[2]
 assert all(not old[i].current()for i in a)and all(old[i].current()for i in other);panel('prior_A_same_CAS')
 g.invalidate_sources();lal=[rebind(l)for l in la];ppa=issue_prior(pa.base,pa.axis,lal);inds=g.replace_prior(0,ppa);g.admit(inds)
 assert all(not old[i].current()and g.state.handles[i].current()for i in a);assert all(g.state.handles[i]is old[i]and old[i].current()for i in other)
 panel('prior_A_requalified')
 # Query source exception inside rejected domain, then revoke/tombstone.
 s=next(s for s in samples if mapping[slot(s.cell)]=='random');event='actual-fact-exception'
 for o in cs.values():
  ops=tuple(Write(paired(event,'held-exception-'+z,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time)),None)for z in ('red','blue'));o.write(ops)
 panel('observed_exception')
 for o in cs.values():
  ops=tuple(Revoke(_receipt(p))for p,row in o.owner._active.values() if row.event==event);o.write(ops)
 panel('revoked_exception');assert last['raw']['results'][samples.index(s)]['status']=='revoked_disputed_or_unknown_exception'
 return (fa,ba,ppa,lal,A[4]),dict(seed=seed,model_heap=g.size(),target_fit=len(b.fit),cal=len(b.cal),guard=len(b.guard_samples),rows=rows)
if __name__=='__main__':
 A=build_prior(284201);B=build_prior(284211);out=[];p=Path(__file__).with_name('results.json')
 for seed,mp in ((284221,MAPS[0]),(284223,MAPS[1])):
  A,z=run_target(seed,mp,A,B);out.append(z);p.write_text(json.dumps(out,indent=2)+'\n');print(seed,[(x['phase'],x['near'])for x in z['rows']],flush=True)
