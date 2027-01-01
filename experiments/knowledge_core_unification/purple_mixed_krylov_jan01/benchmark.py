"""Same frozen dev policy, cheap pooled geometry cap vs prior fixed selector.
Fresh actual sources, strong nominal and exact-budget full and stock/shared flat.
"""
from pathlib import Path
from time import perf_counter
from hashlib import sha256
from collections import Counter
import json,sys,resource,random
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,PersistentAtlas,CodecPolicy
from ..purple_shared_basis_jan01.codec import Policy as MPolicy
from ..purple_shared_basis_jan01.gate import match
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.certificate import validate_issue
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_compact_sole_jan01.heap_probe import retained
from ..purple_adaptive_lu_jan01.read import geometry_shape
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_pooled_geometry_jan01.read import ExactBudgetFullReader,cheap_meta
from .read import Reader,Policy
from ..purple_krylov_residual_jan01.rank_audit import audit_current
from ..purple_krylov_residual_jan01.native import status as native_status
from ..purple_krylov_residual_jan01.read import Reader as Prior,Policy as PriorPolicy
from .fused import status as fused_status
from ..purple_pooled_geometry_jan01.pool import TOTAL,WORK
P=Path(__file__).parent
MODES=('stock_flat','shared_flat','full_integer','selected_full','prior_native','prior_adaptive','fused64','paired_fp64','mixed','adaptive')
CONTROLLED=MODES[3:]
HELD=((25941,48,'repeated',24),(25943,96,'correlated',48),(25947,128,'unstructured',64))
def timed(fn):t=perf_counter();x=fn();return x,(perf_counter()-t)*1e3
class Arm:
 def __init__(self,m,seed,n,regime,cs,policy,prior_policy,fixed,paired):
  self.mode=m;self.owner,self.f,self.p,self.r=make(seed,n,regime,cs);self.reader=None;t=perf_counter();cap=4<<20
  if m=='stock_flat':
   PersistentAtlas.attach(self.owner,share_metadata=True);self.g=PersistentCompactGate(self.owner,CodecPolicy(('sense',),seed,representation='flat',locality='direct'),cap);self.body=None
  else:
   geo=m!='shared_flat';cb=448<<10 if geo else 0;pb=96<<10 if geo else 0
   self.body=Body.open(self.owner,MPolicy(('sense',),seed,'geo'if geo else'flat',True,lattice_bits=40),cap,cache_budget=cb,pair_budget=pb,share_metadata=True);self.g=self.body.gate
   if m in ('prior_native','prior_adaptive'):self.reader=Prior(self.g,prior_policy,'pcg'if m=='prior_native'else'adaptive',kernel='native')
   elif m in CONTROLLED:self.reader=Reader(self.g,policy,{'selected_full':'selected_full','fused64':'fused64','paired_fp64':paired,'mixed':fixed,'adaptive':'adaptive'}[m])
  self.build=(perf_counter()-t)*1e3
 def cold(self):
  c=getattr(self.g,'cache',None)
  if c is not None and self.mode not in CONTROLLED:
   c.entries.clear();c.bytes=0
   if hasattr(c,'pairs'):c.pairs.entries.clear();c.pairs.bytes=0
  if self.reader:self.reader.cold()
 def read(self,ks):return self.reader.read_batch(self.g.issued,ks)if self.reader else self.g.issued.read_batch(ks)
 def authorised(self,ks):validate_issue(self.g.issued);return self.g.issued.read_batch(ks)
 def update(self,ops):
  old=self.g.issued;n=len(self.owner._journal);t=perf_counter()
  if self.mode in CONTROLLED:self.reader.before_source()
  change=self.body.write(ops)if self.body else self.g.write(ops)
  if self.mode in CONTROLLED:self.reader.after_source()
  ms=(perf_counter()-t)*1e3;assert change.status=='source_and_memory_current'and not old.current()and self.g.issued.current()and len(self.owner._journal)-n==len(ops)
  if self.reader:assert all(s=='stale_or_pending'for s,_ in self.reader.read_batch(old,(tuple(old.memory._index)[0],)))
  return dict(ms=ms,writes=len(ops),epoch=self.g.issued.epoch,source=self.g.issued.source_seal,generation=self.g.issued.generation,metrics=dict(self.g.issued.metrics))
 def allocation(self):
  a=self.g.allocation();geo=self.reader.accounting()if self.reader else getattr(self.g,'cache',None).accounting()if hasattr(self.g,'cache')else{}
  if self.mode in CONTROLLED:
   z=geo['pool'];total=z['modeled'];actual=z['actual_aux_heap'];assert actual<=TOTAL and total<=TOTAL and z.get('modeled_work_peak',0)<=WORK and z.get('modeled_resident_plus_work_peak',0)<=TOTAL+WORK
  elif self.mode=='full_integer':
   total=geo['bytes'];c=self.g.cache;actual=heap((c.entries,c.pairs.entries,c.stats,c.pairs.stats))+1024
  else:total=actual=0
  assert total<=TOTAL
  return dict(combined=a['combined'],source=a['total'],m_wire=a['m_wire'],slots=a['slots'],pages=a['pages'],cache=geo,geometry_bytes=total,actual_aux_heap=actual,retained=retained(self.g,self.body,self.reader),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def equal(arms,outputs,keys):
 ref=outputs['full_integer'];pos=0
 for m,v in outputs.items():
  for k,(s,f),(a,b)in zip(keys,v,ref,strict=True):
   assert s==a,(m,k,s,a)
   if s=='recovered':
    if m=='stock_flat':assert _same_field(f,b)
    else:assert f.rows==b.rows,(m,k)
    truth=factual(arms[m].owner,_probe(k)).paired
    if m=='stock_flat':assert _same_field(f,truth)
    else:assert match(f,truth,arms[m].g.policy)
  if m=='full_integer':pos=sum(s=='recovered'for s,_ in v)
 return pos

def run(seed,n,regime,cs):
 raw=(P/'dev_policy.json').read_bytes();dev=json.loads(raw);require_policy=Policy(tuple(tuple(x)for x in dev['policy']));policy_hash=sha256(raw).hexdigest();assert seed not in {x[0]for x in dev['dev']};pr=json.loads((P.parent/'purple_krylov_residual_jan01'/'dev_policy_native.json').read_bytes());prior_policy=PriorPolicy(tuple(tuple(x)for x in pr['policy']));fixed=dev['fixed_mixed'];paired=dev['paired_fp64'];arms={m:Arm(m,seed,n,regime,cs,require_policy,prior_policy,fixed,paired)for m in MODES};ref=arms['full_integer'];print(seed,'built',[(m,round(x.build))for m,x in arms.items()],flush=True);rng=random.Random(seed);stages=[];updates=[];rank_seen=set();ranks=[dict(phase='initial',**audit_current(ref.g.issued,rank_seen))]
 def parity():
  assert all(x.owner.dumps()==ref.owner.dumps()and x.g.issued.source_seal==ref.g.issued.source_seal and x.g.issued.epoch==ref.g.issued.epoch for x in arms.values());assert all(arms[m].g.issued.generation==ref.g.issued.generation for m in CONTROLLED)
 def query(name,groups,cold=False):
  if cold:
   for x in arms.values():x.cold()
  prior={m:dict(x.reader.stats)for m,x in arms.items()if x.reader};logs=[];parity()
  for ks in groups:
   times={};outs={}
   for m in rng.sample(list(MODES),len(MODES)):
    x=arms[m];o,ms=timed(lambda:x.read(ks));times[m]=ms;outs[m]=o
   z,ms=timed(lambda:ref.authorised(ks));assert z==outs['full_integer'];pos=equal(arms,outs,ks);logs.append(dict(n=len(ks),positive=pos,negative=len(ks)-pos,ms=times,authorized_full_ms=ms))
  al={m:x.allocation()for m,x in arms.items()};delta={m:{k:v-prior[m].get(k,0)for k,v in x.reader.stats.items()if k.startswith(('why_','path_','full_fallback'))}for m,x in arms.items()if x.reader};stages.append(dict(phase=name,queries=logs,allocation=al,decisions=delta));print(seed,name,len(logs),{m:round(sum(x['ms'][m]for x in logs),1)for m in MODES},delta.get('adaptive'),flush=True)
 pages=ref.g.issued.pages;hist=dict(Counter(p.width for p in pages));dense=max(pages,key=lambda p:(len(p.slots),p.width));candidates=[];anchors=[]
 for p in pages:
  for s in p.slots:
   l,co=geometry_shape(p,ref.g.policy,(s.key,))
   if l is None:anchors.append(s.key)
   elif len(l.keys)>1:candidates.append((len(co)/l.r,-l.r,s.key,l,co,p))
 if candidates:
  _,_,k,l,co,hp=min(candidates,key=lambda z:z[:3]);hot=(k,);threshold=3;hot_info=dict(r=l.r,k=len(co),threshold=threshold,width=l.width,slots=len(hp.slots))
 else:hot=(dense.slots[0].key,);threshold=None;hot_info=dict(anchor_or_singleton=True)
 four=tuple(s.key for s in dense.slots[:4]);allpage=tuple(s.key for s in dense.slots);allkeys=tuple(ref.g.issued.memory._index);missing=(key('spare',('lab','absent',7)),);other=next((z[2]for z in candidates if z[2]!=hot[0]),allkeys[-1]);
 parity();query('cold_single',[hot],True);query('short_burst8',[hot]*8)
 if threshold is not None:query('adversarial_threshold_burst',[hot]*threshold+[(other,)],True)
 query('long_hot128',[hot]*128,True);query('alternating_hot',[hot,(other,)]*16);query('dense_four',[four]*16);query('dense_full_page',[allpage]*8)
 query('random16',[tuple(rng.sample(allkeys,min(16,len(allkeys))))for _ in range(8)]);query('cold_disjoint',[ (k,)for k in rng.sample(allkeys,min(16,len(allkeys))) ],True)
 if anchors:query('anchor_only',[(anchors[0],)]*8)
 query('absence',[missing]);query('complete_initial',[allkeys[i:i+128]for i in range(0,len(allkeys),128)])
 for name,ops in operations(ref.f,ref.p,ref.r):
  r={m:x.update(ops)for m,x in arms.items()};updates.append(dict(phase=name,arms=r));parity();ranks.append(dict(phase=name,**audit_current(ref.g.issued,rank_seen)));chosen=tuple(key(w,ref.p[w])for w in (list(ref.f)[-2],list(ref.f)[-1],list(ref.f)[len(ref.f)//3]))+(key('spare',ref.p[list(ref.f)[3]]),);query(name,[hot,hot,hot,hot,chosen,tuple(rng.sample(allkeys,min(4,len(allkeys))))])
 final=tuple(ref.g.issued.memory._index);query('complete_final',[final[i:i+128]for i in range(0,len(final),128)])
 return dict(seed=seed,n=n,regime=regime,context_size=cs,status='complete',width_histogram=hist,hot=hot_info,policy_sha=policy_hash,policy=require_policy.bins,policy_note='W33 dev-only frozen variants; W32 frozen prior native table; no held tuning; independent modular rank audit separate',build={m:x.build for m,x in arms.items()},stages=stages,updates=updates,rank_audits=ranks,native=native_status(),fused=fused_status(),fixed_mixed=fixed,paired_fp64=paired)
if __name__=='__main__':
 seed=int(sys.argv[1]);n=int(sys.argv[2]);regime=sys.argv[3];cs=int(sys.argv[4]);x=run(seed,n,regime,cs);(P/f'result_{seed}.json').write_text(json.dumps(x,indent=2)+'\n');print('done',seed,flush=True)
