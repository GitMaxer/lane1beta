"""Actual sole transport M versus strong original and raw wrapper controls.
Original semantic M bytes independently reconstructed outside timed scopes.
"""
from pathlib import Path
from collections import Counter
from time import perf_counter_ns,perf_counter
import json,sys,resource,random
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,CodecPolicy
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_shared_basis_jan01.codec import Policy,Memory
from ..purple_shared_basis_jan01.gate import match
from ..purple_persistent_shared_jan01.gate import PersistentSharedGate
from ..purple_persistent_shared_jan01.observer import Closure
from ..purple_persistent_shared_jan01.certificate import validate_issue
from ..purple_vector_capture_jan01.capture import revise as vector_revise
from ..purple_vector_lattice_jan01.read import Geo,Flat
from ..purple_integer_issued_query_jan01.world import make
from ..purple_incremental_factor_jan01.world import schedule
from ..purple_pooled_geometry_jan01.read import cheap_meta
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_compact_sole_jan01.heap_probe import retained
from ..purple_hkb_public_interface_jan01.interface import SourceChange
from ..purple_concrete_shared_body_jan01.body import op_proofs
from .gate import TransportGate,inventory
from .read import Reader,TOTAL
from .test_transport import raw_count,original_wire
P=Path(__file__).parent
MODES=('stock_flat','original_flat','original_geo_full','original_geo32','original_geo64','transport_flat_raw','transport_flat_generic','transport_geo_raw','transport_geo_generic','transport_geo_outer','transport_geo_outer_full')
HELD=((27141,48,'repeated',24),(27143,96,'correlated',48),(27147,128,'unstructured',64))
DEV=((27101,48,'repeated',24),(27103,96,'correlated',48),(27107,128,'unstructured',64))
class Arm:
 def __init__(self,m,seed,n,regime,c,cap=4<<20):
  self.mode=m;self.owner,self.f,self.p,self.r=make(seed,n,regime,c);self.reader=None;self.closure=None;self.stats=Counter();t=perf_counter();self.geo='geo'in m;self.transport=m.startswith('transport')
  if m=='stock_flat':
   PersistentAtlas.attach(self.owner,share_metadata=True);self.g=PersistentCompactGate(self.owner,CodecPolicy(('sense',),seed,representation='flat',locality='direct'),cap)
  else:
   pol=Policy(('sense',),seed,'geo'if self.geo else'flat',True,lattice_bits=40)
   if self.transport:
    method='raw'if 'raw'in m else'generic'if 'generic'in m else'geo';self.g=TransportGate(self.owner,pol,cap,method,cache_budget=TOTAL if self.geo else 0,pair_budget=0,share_metadata=True)
    if self.geo and not m.endswith('full'):self.reader=Reader(self.g,32)
   else:
    PersistentAtlas.attach(self.owner,share_metadata=True);self.g=PersistentSharedGate(self.owner,pol,cap,cache_budget=TOTAL if self.geo else 0,pair_budget=0);self.closure=Closure(self.g)
    if self.geo and not m.endswith('full'):self.reader=Geo(self.g,64 if m.endswith('64')else 32,'vector')
    elif not self.geo:self.reader=Flat(self.g,'vector')
  self.build=(perf_counter()-t)*1e3
 def cold(self):
  if self.geo and self.reader:self.reader.cold()
  else:
   c=getattr(self.g,'cache',None)
   if c is not None and hasattr(c,'entries'):c.entries.clear();c.bytes=0
   if c is not None and hasattr(c,'pairs'):c.pairs.entries.clear();c.pairs.bytes=0
 def read(self,ks):return self.reader.read_batch(self.g.issued,ks)if self.reader else self.g.issued.read_batch(ks)
 def old_write(self,ops):
  g=self.g;proofs=op_proofs(self.owner,ops);t=perf_counter_ns();d=g.commit(g.prepare(g.issued,ops));self.stats['commit_ns']+=perf_counter_ns()-t;self.stats['commit_calls']+=1;self.closure.consume();t=perf_counter_ns()
  try:c=vector_revise(g.issued,d.root,d.affected,g.cache,self.stats,'vector')
  except (ValueError,TypeError,AttributeError):self.stats['candidate_fallback']+=1;c=g.build_candidate(d)
  self.stats['candidate_ns']+=perf_counter_ns()-t;t=perf_counter_ns();x=g.issue(c,d);self.stats['issue_ns']+=perf_counter_ns()-t;self.stats['issue_calls']+=1;return SourceChange(x.epoch,x.generation,x.source_seal,'source_and_memory_current',d.affected,proofs,None)
 def update(self,ops):
  g=self.g;old=g.issued;n=len(self.owner._journal);pins={id(p):p.pin if self.transport else p.seal for p in old.pages};t=perf_counter()
  fn=(lambda:g.write(ops))if self.transport or self.mode=='stock_flat'else(lambda:self.old_write(ops))
  v=self.reader.controlled(fn)if self.geo and self.reader else fn();ms=(perf_counter()-t)*1e3;assert v.status=='source_and_memory_current'and not old.current()and self.g.issued.current()and len(self.owner._journal)-n==len(ops)
  new=g.issued;unchanged=[p for p in new.pages if id(p)in pins];assert all((p.pin if self.transport else p.seal)==pins[id(p)]and g._page_pins[id(p)][0]is p and g._page_pins[id(p)][1]==pins[id(p)]for p in unchanged)
  return dict(ms=ms,writes=len(ops),epoch=new.epoch,source=new.source_seal,generation=new.generation,old_generation=old.generation,unchanged_pages=len(unchanged),pages=len(new.pages),metrics=dict(new.metrics))
 def allocation(self):
  a=self.g.allocation();r=self.reader.accounting()if self.reader else{};c=getattr(self.g,'cache',None);actual=0;charge=0
  if self.geo and self.reader:
   q=r['pool'];actual=q['actual_aux_heap'];charge=q['charged'];assert actual<=charge<=TOTAL
  elif self.geo and c:actual=heap((c.entries,c.pairs.entries,c.stats,c.pairs.stats))+1024
  elif self.reader:actual=heap(self.reader.stats)+1024
  return dict(combined=a['combined'],source=a['total'],m_wire=a['m_wire'],slots=a['slots'],pages=a['pages'],actual_aux_heap=actual,geometry_charge=charge,retained=retained(self.g,self.reader,self.closure,self.stats),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,reader=r,stats=dict(self.g.stats)if self.transport else dict(self.stats),m=a.get('m',{}))
def equal(arms,outputs,keys):
 ref=outputs['original_geo_full'];pos=0
 for m,v in outputs.items():
  for k,(s,f),(a,b)in zip(keys,v,ref,strict=True):
   assert s==a,(m,k,s,a)
   if s=='recovered':
    if m=='stock_flat':assert _same_field(f,b)
    else:assert f.rows==b.rows,(m,k)
    truth=factual(arms[m].owner,_probe(k)).paired
    if m=='stock_flat':assert _same_field(f,truth)
    else:assert match(f,truth,arms[m].g.policy)
  if m=='original_geo_full':pos=sum(s=='recovered'for s,_ in v)
 return pos
def run(seed,n,regime,c,short=False):
 arms={m:Arm(m,seed,n,regime,c)for m in MODES};ref=arms['original_geo_full'];rng=random.Random(seed);stages=[];updates=[];audit=[]
 def parity(name):
  assert all(q.owner.dumps()==ref.owner.dumps()and q.g.issued.source_seal==ref.g.issued.source_seal and q.g.issued.epoch==ref.g.issued.epoch for q in arms.values());base={m:arms[m].g.issued.memory.wire()for m in ('original_flat','original_geo_full')};t=perf_counter_ns();num=0
  for m,q in arms.items():
   if m=='stock_flat':continue
   x=q.g.issued;other=arms['original_geo_full'if q.geo else'original_flat'].g.issued;assert x.generation==other.generation
   if q.transport:inventory(x.memory,x.root,x.count,q.g._page_pins);assert original_wire(x)==base['original_geo_full'if q.geo else'original_flat'];num+=1
   else:validate_issue(x);assert x.memory.wire()==base['original_geo_full'if q.geo else'original_flat']
  audit.append(dict(phase=name,restored_memories=num,ms=(perf_counter_ns()-t)/1e6))
 def query(name,groups,cold=False):
  if cold:
   for q in arms.values():q.cold()
  parity(name);logs=[];times=Counter()
  for ks in groups:
   out={};ms={}
   for m in rng.sample(list(MODES),len(MODES)):
    t=perf_counter();out[m]=arms[m].read(ks);ms[m]=(perf_counter()-t)*1e3;times[m]+=ms[m]
   p=equal(arms,out,ks);logs.append(dict(n=len(ks),positive=p,negative=len(ks)-p,ms=ms))
  stages.append(dict(phase=name,queries=logs,ms=dict(times),allocation={m:q.allocation()for m,q in arms.items()}));print(seed,name,{m:round(v,1)for m,v in times.items()},flush=True)
 x=ref.g.issued;allk=tuple(x.memory._index);hp=tuple(p.slots[0].key for p in sorted(x.pages,key=lambda p:-cheap_meta(p,x.memory.policy,()).r)[:3]);ids=list(ref.f);spare=key('spare',ref.p[ids[3]]);victim=key(ids[-1],ref.p[ids[-1]]);missing=key('spare',('lab','absent',7));query('cold16',[(k,)for k in rng.sample(allk,min(16,len(allk)))],True);query('hot1',[(hp[0],)]*32);query('hot3',[(hp[i%len(hp)],)for i in range(32)]);query('mixed16',[tuple(rng.sample(allk,min(16,len(allk))))for _ in range(4)])
 for i,(name,warm,ops) in enumerate(schedule(ref.f,ref.p,ref.r)):
  if short and i>3:break
  x=ref.g.issued;pg=x.pages[x.memory._index[warm]]if warm in x.memory._index else x.pages[0];query('warm:'+name,[tuple(s.key for s in pg.slots)]);u={m:arms[m].update(ops)for m in rng.sample(list(MODES),len(MODES))};updates.append(dict(phase=name,arms=u));parity('write:'+name);query('post:'+name,[(warm,spare,victim,missing),tuple(rng.sample(allk,min(4,len(allk))))]);print(seed,name,'writes',{m:round(v['ms'],1)for m,v in u.items()},flush=True)
 final=tuple(ref.g.issued.memory._index);query('complete_final',[final[i:i+128]for i in range(0,len(final),128)]);no_raw={m:raw_count(q.g)for m,q in arms.items()if q.transport};assert not any(no_raw.values());return dict(seed=seed,n=n,regime=regime,context_size=c,status='complete',short=short,build={m:q.build for m,q in arms.items()},stages=stages,updates=updates,independent_restored_audit=audit,no_raw_M_reachable=no_raw)
if __name__=='__main__':
 seed=int(sys.argv[1]);n=int(sys.argv[2]);regime=sys.argv[3];c=int(sys.argv[4]);d=run(seed,n,regime,c,bool(int(sys.argv[5]))if len(sys.argv)>5 else False);(P/f'result_{seed}.json').write_text(json.dumps(d,indent=2)+'\n');print('done',seed,flush=True)
