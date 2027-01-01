"""Fresh actual source selective exact direct lattice read vs strong full/flat.
Equal configured total resident geometry cache: 448KiB full, common224+selective224.
No proposal competitor path; complete source audit and actual source churn.
"""
from pathlib import Path
from time import perf_counter
from collections import Counter
import json,sys,resource,random
import numpy as np
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,PersistentAtlas,CodecPolicy
from ..purple_shared_basis_jan01.codec import Policy
from ..purple_shared_basis_jan01.gate import match
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.certificate import validate_issue
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_compact_sole_jan01.heap_probe import retained
from .read import SelectiveReader
P=Path(__file__).parent
MODES=('stock_flat','shared_flat','full_integer','adjoint','dual')
DEV=(25401,48,'correlated',24)
HELD=((25411,48,'repeated',24),(25413,96,'correlated',48),(25417,128,'unstructured',64))
def timed(fn):t=perf_counter();x=fn();return x,(perf_counter()-t)*1e3
class Arm:
 def __init__(self,m,seed,n,regime,cs):
  self.mode=m;self.owner,self.f,self.p,self.r=make(seed,n,regime,cs);self.reader=None;t=perf_counter();cap=4<<20
  if m=='stock_flat':
   PersistentAtlas.attach(self.owner,share_metadata=True);self.g=PersistentCompactGate(self.owner,CodecPolicy(('sense',),seed,representation='flat',locality='direct'),cap);self.body=None
  else:
   geo=m!='shared_flat';cb=448<<10 if m=='full_integer'else 224<<10 if geo else 0;pb=96<<10 if m=='full_integer'else 64<<10 if geo else 0
   self.body=Body.open(self.owner,Policy(('sense',),seed,'geo'if geo else'flat',True,lattice_bits=40),cap,cache_budget=cb,pair_budget=pb,share_metadata=True);self.g=self.body.gate
   if m in ('adjoint','dual'):self.reader=SelectiveReader(self.g,224<<10,m,fallback=True,total_budget=448<<10)
  self.build=(perf_counter()-t)*1e3
 def cold(self):
  c=getattr(self.g,'cache',None)
  if c is not None:
   c.entries.clear();c.bytes=0
   if hasattr(c,'pairs'):c.pairs.entries.clear();c.pairs.bytes=0
  if self.reader:self.reader.cache.clear()
 def read(self,ks):return self.reader.read_batch(self.g.issued,ks)if self.reader else self.g.issued.read_batch(ks)
 def authorised(self,ks):validate_issue(self.g.issued);return self.g.issued.read_batch(ks)
 def update(self,ops):
  old=self.g.issued;n=len(self.owner._journal);change,ms=timed(lambda:self.body.write(ops)if self.body else self.g.write(ops));assert change.status=='source_and_memory_current'and not old.current()and self.g.issued.current()and len(self.owner._journal)-n==len(ops)
  if self.reader:assert all(s=='stale_or_pending'for s,_ in self.reader.read_batch(old,(tuple(old.memory._index)[0],)))
  return dict(ms=ms,writes=len(ops),epoch=self.g.issued.epoch,source=self.g.issued.source_seal,generation=self.g.issued.generation,metrics=dict(self.g.issued.metrics))
 def allocation(self):
  a=self.g.allocation();geo=self.reader.accounting()if self.reader else getattr(self.g,'cache',None).accounting()if hasattr(self.g,'cache')else{};total=(geo['common']['bytes']+geo['selective']['bytes'])if self.reader else geo.get('bytes',0);assert total<=448<<10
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
 arms={m:Arm(m,seed,n,regime,cs)for m in MODES};ref=arms['full_integer'];print(seed,'built',[(m,round(x.build))for m,x in arms.items()],flush=True);rng=random.Random(seed);stages=[];updates=[]
 def parity():
  assert all(x.owner.dumps()==ref.owner.dumps()and x.g.issued.source_seal==ref.g.issued.source_seal and x.g.issued.epoch==ref.g.issued.epoch for x in arms.values());assert all(arms[m].g.issued.generation==ref.g.issued.generation for m in ('adjoint','dual'))
 def query(name,groups,cold=False):
  if cold:
   for x in arms.values():x.cold()
  logs=[];parity()
  for ks in groups:
   times={};outs={};authorised=None
   for m in rng.sample(list(MODES),len(MODES)):
    x=arms[m];o,ms=timed(lambda:x.read(ks));times[m]=ms;outs[m]=o
   # Same authenticated complete preflight as selective; strongest actual
   # current full read above also retained independently.
   z,ms=timed(lambda:ref.authorised(ks));assert z==outs['full_integer'];authorised=ms
   pos=equal(arms,outs,ks);logs.append(dict(n=len(ks),positive=pos,negative=len(ks)-pos,ms=times,authorized_full_ms=authorised))
  al={m:x.allocation()for m,x in arms.items()};stages.append(dict(phase=name,queries=logs,allocation=al));print(seed,name,len(logs),{m:round(sum(x['ms'][m]for x in logs),1)for m in MODES},flush=True)
 pages=ref.g.issued.pages;hist=dict(Counter(p.width for p in pages));dense=max(pages,key=lambda p:(len(p.slots),p.width));hot=(dense.slots[0].key,);four=tuple(s.key for s in dense.slots[:4]);allpage=tuple(s.key for s in dense.slots);allkeys=tuple(ref.g.issued.memory._index);missing=(key('spare',('lab','absent',7)),)
 parity();query('cold_single',[hot],True);query('warm_single',[hot]*32);query('warm_four',[four]*16);query('warm_full_page',[allpage]*8)
 query('mixed_random16',[tuple(rng.sample(allkeys,min(16,len(allkeys))))for _ in range(8)]);query('absence',[missing]);query('complete_initial',[allkeys[i:i+128]for i in range(0,len(allkeys),128)])
 for name,ops in operations(ref.f,ref.p,ref.r):
  r={m:x.update(ops)for m,x in arms.items()};updates.append(dict(phase=name,arms=r));parity();chosen=tuple(key(w,ref.p[w])for w in (list(ref.f)[-2],list(ref.f)[-1],list(ref.f)[len(ref.f)//3]))+(key('spare',ref.p[list(ref.f)[3]]),)
  query(name,[hot,chosen,tuple(rng.sample(allkeys,min(4,len(allkeys))))])
 final=tuple(ref.g.issued.memory._index);query('complete_final',[final[i:i+128]for i in range(0,len(final),128)])
 return dict(seed=seed,n=n,regime=regime,context_size=cs,status='complete',width_histogram=hist,hot_page=dict(slots=len(dense.slots),width=dense.width,residual_facets=sum(dense.metadata(ref.g.memory.policy if hasattr(ref.g,'memory')else ref.g.policy)[2])),build={m:x.build for m,x in arms.items()},stages=stages,updates=updates)
if __name__=='__main__':
 seed=int(sys.argv[1]);n=int(sys.argv[2]);regime=sys.argv[3];cs=int(sys.argv[4]);x=run(seed,n,regime,cs);(P/f'result_{seed}.json').write_text(json.dumps(x,indent=2)+'\n');print('done',seed,flush=True)
