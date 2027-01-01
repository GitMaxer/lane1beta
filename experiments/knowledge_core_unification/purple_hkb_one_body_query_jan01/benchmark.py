"""Fresh learned single-authority M containing actual independent query prefixes."""
from pathlib import Path
from dataclasses import asdict
from collections import Counter
import json
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,request,field
from ..purple_hkb_deep_law_jan01.law import HistoryIndex
from ..purple_hkb_fast_tape_jan01.law import admit
from ..purple_hkb_same_owner_tape_jan01.observer import Observer
from ..purple_hkb_same_owner_tape_jan01.benchmark import eq
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,PersistentAtlas,CodecPolicy
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_hkb_one_owner_domains_jan01.gate import OneOwnerDomains
from ..purple_hkb_packed_domains_jan01.read import predict as baseline
from ..purple_hkb_packed_domains_jan01.domains import slot
from ..purple_hkb_patch_bank_jan01.bank import heap
from ..purple_hkb_public_interface_jan01.interface import Revoke
from ..purple_hkb_law_exchange_jan01.exchange import _IssuedM
from .fixture import build,prefix_ops,actual_target_ops
from .exchange import issue,verify

def timed(fn):
 t=perf_counter();r=fn();return r,(perf_counter()-t)*1e3
def equivalent(a,b):
 x=dict(a);y=dict(b);wa=x.pop('weights');wb=y.pop('weights');pa=x.pop('source_pins');pb=y.pop('source_pins');assert x==y,(x,y)
 # Actual separate authority binds its own claim proof; compare raw source
 # id/rev/group/packet SHA, not cross-owner claim digest equality.
 assert [p[:4]for p in pa]==[p[:4]for p in pb] and all(a[4]!=b[4]for a,b in zip(pa,pb,strict=True))
 assert (wa is None)==(wb is None)
 if wa is None:return 0.
 z=float(np.max(np.abs(np.asarray(wa)-wb)));assert z<1e-8;return z
def run(seed):
 w,d,l=build(seed);body=d.actual.body;owner=body.owner;active=d.active();samples=[s for i in active for s in [x for x in w.held if slot(x.cell)==i][:3]]
 qs=tuple((request(s),8)for s in samples)
 # Matched authority-separation control: same qualified training source
 # journal/model, one actual training M plus a distinct real query owner/M.
 o=KnowledgeBody.loads(owner.dumps());PersistentAtlas.attach(o);b=PersistentCompactGate(o,body.policy,100000000);obs=Observer(b);eq(d.tape,obs.tape)
 dup=admit(obs.tape,8,l.spec,l.cal_mae,l.cal_max,l.fit_count,l.cal_count,l.groups,l.support);ctrl=OneOwnerDomains(obs,dup);assert ctrl.active()==active
 q=KnowledgeBody('separate-query-'+str(seed),[i for s in samples for i in s.ids],SCHEMA);w.install(q,samples,(0,1),'held-prefix')
 cb=CompactGate(q,CodecPolicy(tuple(sorted(SCHEMA)),seed,representation='flat',locality='direct'),100000000)
 w.install(w.truth,samples,(2,),'held-truth')
 before=d.tape.roots_for(8);h=d.state.handles;raw0=issue(d,qs);writes=prefix_ops(samples,'held-prefix');z=[]
 start=perf_counter()
 for i in range(0,len(writes),60):
  a=d.transact(writes[i:i+60]);assert a['domain_state']=='current'and a['invalidated_domains']==();z.append(a)
 source_ms=(perf_counter()-start)*1e3
 assert d.tape.roots_for(8)==before and all(a is b for a,b in zip(h,d.state.handles,strict=True));assert l.current()and not verify(raw0,d,qs)
 current,ms=timed(lambda:issue(d,qs));ok,vm=timed(lambda:verify(current,d,qs));assert ok;frame=json.loads(current)
 old_hist=HistoryIndex.issue(owner,capacity=4096);old=[baseline(_IssuedM(body),r,f,d,old_hist).status for r,f in qs]
 assert all(r=='source_group_overlap'for r in old)
 gold_hist=HistoryIndex.issue(q,capacity=4096)
 ref,refms=timed(lambda:[asdict(baseline(_IssuedM(cb),r,f,ctrl,gold_hist))for r,f in qs]);ref=json.loads(json.dumps(ref))
 errs=[];num=[]
 for s,r,sr in zip(samples,frame['results'],ref,strict=True):
  num.append(equivalent(r['result'],sr));assert r['status']=='hypothesis';errs.append(float(np.max(np.abs(np.asarray(r['result']['weights'])-field(factual(w.truth,_probe(request(s).target)))[8][1]))))
 one_heap=heap((body,d.actual,d));split_heap=heap((b,obs,ctrl,cb))
 # Source acquisition after the held test is frozen; actual query target
 # enters experience, local capability may require explicit requalification.
 s=samples[0];j=slot(s.cell);h0=d.state.handles;new=d.transact(actual_target_ops(s,'held-truth'));assert new['invalidated_domains']==(j,)
 f2=json.loads(issue(d,qs));assert f2['results'][0]['status']=='observed_fact'and f2['results'][0]['domain_model']is None
 for i in active:
  if i!=j:assert d.state.handles[i] is h0[i] and h0[i].current()
 rv=tuple(Revoke(_receipt(p))for p,r in owner._active.values() if r.event==s.tag+'-event-2');gone=d.transact(rv);assert gone['invalidated_domains']==(j,)
 restore=d.confirm();assert j in restore['admitted'] and not h0[j].current()
 final=json.loads(issue(d,qs));assert final['results'][0]['status']=='revoked_disputed_or_unknown_exception'
 for r,p in zip(final['results'][1:],frame['results'][1:],strict=True):
  assert r['status']==p['status']=='hypothesis' and np.max(np.abs(np.array(r['result']['weights'])-p['result']['weights']))<1e-12
 return dict(seed=seed,fit=l.fit_count,cal=l.cal_count,active=active,held=len(qs),source_prefix_receipts=len(writes),source_prefix_ms=source_ms,source_transitions=z,
            existing_whole_tape_overlap_refused=len(old),matched_separate_actual_source_parity=len(num),max_cross_numeric=max(num),near_exact=sum(x<1e-6 for x in errs),max_held_error=max(errs),
            one_body_issue_ms=ms,verify_ms=vm,separate_scalar_ms=refms,one_authority_source_plus_M_heap=one_heap,separate_authorities_source_plus_M_heap=split_heap,
            observed_fact=True,observed_source_invalidated_domain=j,tombstone=True,other_held_exact=len(qs)-1,model_heap=d.size(),old_capability_stale=True)
if __name__=='__main__':
 out=[];p=Path(__file__).with_name('results.json')
 for seed in (284721,284723):
  r=run(seed);out.append(r);p.write_text(json.dumps(out,indent=2)+'\n');print(seed,r['held'],r['near_exact'],r['existing_whole_tape_overlap_refused'],r['one_authority_source_plus_M_heap'],r['separate_authorities_source_plus_M_heap'],flush=True)
