"""Frozen dev-only adaptive selected LU row policy, independent held actual sources.
Strong full integer and stock/shared flat; forced row LU ablation, same cache cap.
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
from .read import AdaptiveReader,Policy,geometry_shape
P=Path(__file__).parent
MODES=('stock_flat','shared_flat','full_integer','row_always','adaptive')
HELD=((25511,48,'repeated',24),(25513,96,'correlated',48),(25517,128,'unstructured',64))
def timed(fn):t=perf_counter();x=fn();return x,(perf_counter()-t)*1e3
class Arm:
 def __init__(self,m,seed,n,regime,cs,policy):
  self.mode=m;self.owner,self.f,self.p,self.r=make(seed,n,regime,cs);self.reader=None;t=perf_counter();cap=4<<20
  if m=='stock_flat':
   PersistentAtlas.attach(self.owner,share_metadata=True);self.g=PersistentCompactGate(self.owner,CodecPolicy(('sense',),seed,representation='flat',locality='direct'),cap);self.body=None
  else:
   geo=m!='shared_flat';cb=448<<10 if m=='full_integer'else 224<<10 if geo else 0;pb=96<<10 if m=='full_integer'else 64<<10 if geo else 0
   self.body=Body.open(self.owner,MPolicy(('sense',),seed,'geo'if geo else'flat',True,lattice_bits=40),cap,cache_budget=cb,pair_budget=pb,share_metadata=True);self.g=self.body.gate
   if m in ('row_always','adaptive'):self.reader=AdaptiveReader(self.g,policy)
  self.build=(perf_counter()-t)*1e3
 def cold(self):
  c=getattr(self.g,'cache',None)
  if c is not None:
   c.entries.clear();c.bytes=0
   if hasattr(c,'pairs'):c.pairs.entries.clear();c.pairs.bytes=0
  if self.reader:self.reader.cold()
 def read(self,ks):return self.reader.read_batch(self.g.issued,ks,force='row'if self.mode=='row_always'else None)if self.reader else self.g.issued.read_batch(ks)
 def authorised(self,ks):validate_issue(self.g.issued);return self.g.issued.read_batch(ks)
 def update(self,ops):
  old=self.g.issued;n=len(self.owner._journal);change,ms=timed(lambda:self.body.write(ops)if self.body else self.g.write(ops));assert change.status=='source_and_memory_current'and not old.current()and self.g.issued.current()and len(self.owner._journal)-n==len(ops)
  if self.reader:assert all(s=='stale_or_pending'for s,_ in self.reader.read_batch(old,(tuple(old.memory._index)[0],)))
  return dict(ms=ms,writes=len(ops),epoch=self.g.issued.epoch,source=self.g.issued.source_seal,generation=self.g.issued.generation,metrics=dict(self.g.issued.metrics))
 def allocation(self):
  a=self.g.allocation();geo=self.reader.accounting()if self.reader else getattr(self.g,'cache',None).accounting()if hasattr(self.g,'cache')else{};total=(geo['common']['bytes']+geo['row_cache']['bytes']+geo['demand']['bytes'])if self.reader else geo.get('bytes',0);assert total<=448<<10
  return dict(combined=a['combined'],source=a['total'],m_wire=a['m_wire'],slots=a['slots'],pages=a['pages'],cache=geo,geometry_bytes=total,retained=retained(self.g,self.body,self.reader),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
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
 raw=(P/'dev_policy.json').read_bytes();dev=json.loads(raw);require_policy=Policy(tuple(tuple(x)for x in dev['policy']));policy_hash=sha256(raw).hexdigest();assert seed not in {x[0]for x in dev['dev']};arms={m:Arm(m,seed,n,regime,cs,require_policy)for m in MODES};ref=arms['full_integer'];print(seed,'built',[(m,round(x.build))for m,x in arms.items()],flush=True);rng=random.Random(seed);stages=[];updates=[]
 def parity():
  assert all(x.owner.dumps()==ref.owner.dumps()and x.g.issued.source_seal==ref.g.issued.source_seal and x.g.issued.epoch==ref.g.issued.epoch for x in arms.values());assert all(arms[m].g.issued.generation==ref.g.issued.generation for m in ('row_always','adaptive'))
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
  _,_,k,l,co,hp=min(candidates,key=lambda z:z[:3]);hot=(k,);threshold=require_policy.rule(l.r,len(co))[1];hot_info=dict(r=l.r,k=len(co),threshold=threshold,width=l.width,slots=len(hp.slots))
 else:hot=(dense.slots[0].key,);threshold=None;hot_info=dict(anchor_or_singleton=True)
 four=tuple(s.key for s in dense.slots[:4]);allpage=tuple(s.key for s in dense.slots);allkeys=tuple(ref.g.issued.memory._index);missing=(key('spare',('lab','absent',7)),);other=next((z[2]for z in candidates if z[2]!=hot[0]),allkeys[-1]);
 parity();query('cold_single',[hot],True);query('short_burst8',[hot]*8)
 if threshold is not None:query('adversarial_threshold_burst',[hot]*threshold+[(other,)],True)
 query('long_hot128',[hot]*128,True);query('alternating_hot',[hot,(other,)]*16);query('dense_four',[four]*16);query('dense_full_page',[allpage]*8)
 query('random16',[tuple(rng.sample(allkeys,min(16,len(allkeys))))for _ in range(8)]);query('cold_disjoint',[ (k,)for k in rng.sample(allkeys,min(16,len(allkeys))) ],True)
 if anchors:query('anchor_only',[(anchors[0],)]*8)
 query('absence',[missing]);query('complete_initial',[allkeys[i:i+128]for i in range(0,len(allkeys),128)])
 for name,ops in operations(ref.f,ref.p,ref.r):
  r={m:x.update(ops)for m,x in arms.items()};updates.append(dict(phase=name,arms=r));parity();chosen=tuple(key(w,ref.p[w])for w in (list(ref.f)[-2],list(ref.f)[-1],list(ref.f)[len(ref.f)//3]))+(key('spare',ref.p[list(ref.f)[3]]),);query(name,[hot,hot,hot,hot,chosen,tuple(rng.sample(allkeys,min(4,len(allkeys))))])
 final=tuple(ref.g.issued.memory._index);query('complete_final',[final[i:i+128]for i in range(0,len(final),128)])
 return dict(seed=seed,n=n,regime=regime,context_size=cs,status='complete',width_histogram=hist,hot=hot_info,policy_sha=policy_hash,policy=require_policy.rows,build={m:x.build for m,x in arms.items()},stages=stages,updates=updates)
if __name__=='__main__':
 seed=int(sys.argv[1]);n=int(sys.argv[2]);regime=sys.argv[3];cs=int(sys.argv[4]);x=run(seed,n,regime,cs);(P/f'result_{seed}.json').write_text(json.dumps(x,indent=2)+'\n');print('done',seed,flush=True)
