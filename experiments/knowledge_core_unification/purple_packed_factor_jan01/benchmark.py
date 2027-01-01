"""Actual source-targeted structural churn, same immutable M/source and budget.
Fixed development max edit16; new held source worlds, no outcome tuning.
"""
from pathlib import Path
from time import perf_counter
from collections import Counter
import json,sys,resource,random
from hashlib import sha256
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,PersistentAtlas,CodecPolicy
from ..purple_shared_basis_jan01.codec import Policy as MPolicy
from ..purple_shared_basis_jan01.gate import match
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.certificate import validate_issue
from ..purple_integer_issued_query_jan01.world import make
from ..purple_compact_sole_jan01.heap_probe import retained
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_krylov_residual_jan01.read import Reader as Prior,Policy as PriorPolicy
from ..purple_krylov_residual_jan01.rank_audit import audit_current
from .read import Reader,TOTAL,WORK
from ..purple_native_gram_jan01.read import Reader as NativeGramReader
from ..purple_derived_gram_jan01.read import Reader as PythonReader,NativeControl
from ..purple_native_gram_jan01.kernel import status as native_gram_status
from .factor import status as packed_status
from ..purple_derived_gram_jan01.audit import witness as gram_witness,verify as audit_gram
from .audit import witness,verify as audit_packed
from ..purple_incremental_factor_jan01.world import schedule
P=Path(__file__).parent
MODES=('stock_flat','shared_flat','normal_full','native_full','packed64_pair96','packed64_pair0','packed32_pair96','packed32_pair0','native_cold')
PACKED=MODES[4:8];GEO=MODES[3:];WITNESS=('native_full',*PACKED)
HELD=((26341,48,'repeated',24),(26343,96,'correlated',48),(26347,128,'unstructured',64))
def timed(fn):t=perf_counter();x=fn();return x,(perf_counter()-t)*1e3
class Arm:
 def __init__(self,m,seed,n,regime,c):
  self.mode=m;self.owner,self.f,self.p,self.r=make(seed,n,regime,c);self.reader=None;self.evidence=[];t=perf_counter();cap=4<<20
  if m=='stock_flat':
   PersistentAtlas.attach(self.owner,share_metadata=True);self.g=PersistentCompactGate(self.owner,CodecPolicy(('sense',),seed,representation='flat',locality='direct'),cap);self.body=None
  else:
   geo=m!='shared_flat';self.body=Body.open(self.owner,MPolicy(('sense',),seed,'geo'if geo else'flat',True,lattice_bits=40),cap,cache_budget=TOTAL if geo else 0,pair_budget=(0 if m.endswith('pair0')else 96<<10)if geo else 0,share_metadata=True);self.g=self.body.gate
   if m=='native_cold':self.reader=NativeControl(self.g)
   elif m=='native_full':self.reader=NativeGramReader(self.g,'native_full');self.reader.pool.common.observer=self.capture_gram
   elif m in PACKED:self.reader=Reader(self.g,32 if m.startswith('packed32')else 64);self.reader.pool.common.observer=self.capture
  self.build=(perf_counter()-t)*1e3
 def capture(self,z,kind):self.evidence.append(witness(z,kind))
 def capture_gram(self,ss,l,z,backend):self.evidence.append(gram_witness(ss,l,z)|dict(backend=backend))
 def cold(self):
  if self.reader:self.reader.cold()
  else:
   c=getattr(self.g,'cache',None)
   if c is not None:
    c.entries.clear();c.bytes=0
    if hasattr(c,'pairs'):c.pairs.entries.clear();c.pairs.bytes=0
 def read(self,ks):return self.reader.read_batch(self.g.issued,ks)if self.reader else self.g.issued.read_batch(ks)
 def update(self,ops):
  old=self.g.issued;n=len(self.owner._journal);pins={id(p):p.seal for p in old.pages};c=getattr(self.g,'cache',None);before=dict(c.stats)if c is not None else{};t=perf_counter()
  if self.reader:self.reader.before_source()
  change=self.body.write(ops)if self.body else self.g.write(ops)
  if self.reader:self.reader.after_source()
  ms=(perf_counter()-t)*1e3;assert change.status=='source_and_memory_current'and not old.current()and self.g.issued.current()and len(self.owner._journal)-n==len(ops);delta={k:v-before.get(k,0)for k,v in c.stats.items()}if c is not None else{}
  if self.reader:assert all(s=='stale_or_pending'for s,_ in self.reader.read_batch(old,(tuple(old.memory._index)[0],)))
  new=self.g.issued;unchanged=[p for p in new.pages if id(p)in pins];assert all(p.seal==pins[id(p)]and self.g._page_pins[id(p)][0]is p and self.g._page_pins[id(p)][1]==p.seal for p in unchanged)
  return dict(ms=ms,writes=len(ops),epoch=new.epoch,source=new.source_seal,generation=new.generation,old_generation=old.generation,unchanged_pages=len(unchanged),pages=len(new.pages),metrics=dict(new.metrics),delta=delta)
 def allocation(self):
  a=self.g.allocation();geo=self.reader.accounting()if self.reader else getattr(self.g,'cache',None).accounting()if hasattr(self.g,'cache')else{}
  if self.reader:
   z=geo['pool'];total=z['modeled'];actual=z['actual_aux_heap'];assert actual<=TOTAL and total<=TOTAL and z.get('modeled_work_peak',0)<=WORK and z.get('modeled_resident_plus_work_peak',0)<=TOTAL+WORK
  elif self.mode=='normal_full':
   total=geo['bytes'];c=self.g.cache;actual=heap((c.entries,c.pairs.entries,c.stats,c.pairs.stats))+1024
  else:total=actual=0
  assert total<=TOTAL
  return dict(combined=a['combined'],source=a['total'],m_wire=a['m_wire'],slots=a['slots'],pages=a['pages'],cache=geo,geometry_bytes=total,actual_aux_heap=actual,retained=retained(self.g,self.body,self.reader),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,observer_log_heap=heap(self.evidence),observer_records=len(self.evidence))
def equal(arms,outputs,keys):
 ref=outputs['normal_full'];pos=0
 for m,v in outputs.items():
  for k,(s,f),(a,b)in zip(keys,v,ref,strict=True):
   assert s==a,(m,k,s,a)
   if s=='recovered':
    if m=='stock_flat':assert _same_field(f,b)
    else:assert f.rows==b.rows,(m,k)
    truth=factual(arms[m].owner,_probe(k)).paired
    if m=='stock_flat':assert _same_field(f,truth)
    else:assert match(f,truth,arms[m].g.policy)
  if m=='normal_full':pos=sum(s=='recovered'for s,_ in v)
 return pos

def run(seed,n,regime,c):
 dev=json.loads((P/'development.json').read_bytes());assert seed not in {x[0]for x in dev['dev']};arms={m:Arm(m,seed,n,regime,c)for m in MODES};ref=arms['normal_full'];rng=random.Random(seed);stages=[];updates=[];rank_seen=set();ranks=[dict(phase='initial',**audit_current(ref.g.issued,rank_seen))];print(seed,'built',[(m,round(x.build))for m,x in arms.items()],flush=True)
 def parity():
  assert all(x.owner.dumps()==ref.owner.dumps()and x.g.issued.source_seal==ref.g.issued.source_seal and x.g.issued.epoch==ref.g.issued.epoch for x in arms.values());assert all(arms[m].g.issued.generation==ref.g.issued.generation for m in GEO);[validate_issue(x.g.issued)for m,x in arms.items()if m!='stock_flat']
 def query(name,groups,cold=False,allocation=False):
  if cold:
   for x in arms.values():x.cold()
  logs=[];parity();prior={m:dict(getattr(x.g,'cache').stats)for m,x in arms.items()if hasattr(x.g,'cache')}
  for ks in groups:
   out={};times={}
   for m in rng.sample(list(MODES),len(MODES)):
    x=arms[m];o,ms=timed(lambda:x.read(ks));times[m]=ms;out[m]=o
   pos=equal(arms,out,ks);logs.append(dict(n=len(ks),positive=pos,negative=len(ks)-pos,ms=times))
  z=dict(phase=name,queries=logs,delta={m:{k:v-prior[m].get(k,0)for k,v in x.g.cache.stats.items()}for m,x in arms.items()if m in prior})
  if allocation:z['allocation']={m:x.allocation()for m,x in arms.items()}
  stages.append(z)
 def complete(name):
  ks=tuple(ref.g.issued.memory._index);query(name,[ks[i:i+128]for i in range(0,len(ks),128)],allocation=True)
 ids=list(ref.f);allk=tuple(ref.g.issued.memory._index);missing=key('spare',('lab','absent',7));spare=key('spare',ref.p[ids[3]]);victim=key(ids[-1],ref.p[ids[-1]]);parity();query('cold_initial',[(k,)for k in rng.sample(allk,min(16,len(allk)))],True,True);hp=tuple(p.slots[0].key for p in ref.g.issued.pages[:min(8,len(ref.g.issued.pages))]);query('hot_multi_page_initial',[(hp[i%len(hp)],)for i in range(128)],True,True);query('hot_single_initial',[(hp[0],)]*64,True,True);query('random16_initial',[tuple(rng.sample(allk,min(16,len(allk))))for _ in range(8)],False,True);complete('complete_initial')
 for i,(name,warm,ops) in enumerate(schedule(ref.f,ref.p,ref.r)):
  x=ref.g.issued;pg=x.pages[x.memory._index[warm]]if warm in x.memory._index else x.pages[0];ks=tuple(s.key for s in pg.slots);query('warm:'+name,[ks]);u={m:arms[m].update(ops)for m in rng.sample(list(MODES),len(MODES))};updates.append(dict(phase=name,arms=u));parity();ranks.append(dict(phase=name,**audit_current(ref.g.issued,rank_seen)));query('post:'+name,[(warm,spare,victim,missing),tuple(rng.sample(allk,min(4,len(allk))))],allocation=True);print(seed,name,'writes',{m:round(v['ms'],1)for m,v in u.items()},'packed',{m:{k:u[m]['delta'].get(k,0)for k in('builds','hits','defect_steps','fp64_fallback','fp32_exact','fp64_exact','evictions')}for m in PACKED},flush=True)
  if i%4==3:complete('complete:'+name)
 final=tuple(ref.g.issued.memory._index);query('cold_final_disjoint',[(k,)for k in rng.sample(final,min(16,len(final)))],True,True);hp=tuple(p.slots[0].key for p in ref.g.issued.pages[:min(8,len(ref.g.issued.pages))]);query('hot_multi_page_final',[(hp[i%len(hp)],)for i in range(64)],True,True);complete('complete_final');audits={m:(audit_packed(arms[m].evidence)if m in PACKED else audit_gram(arms[m].evidence))for m in WITNESS};assert all(audits[m]['verified']==len(arms[m].evidence)for m in WITNESS);return dict(seed=seed,n=n,regime=regime,context_size=c,status='complete',policy_note='fixed precision 32/64 × pair reserve0/96KiB factorial; no held retune',native_gram=native_gram_status(),packed_library=packed_status(),witnesses={m:arms[m].evidence for m in WITNESS},audits=audits,build={m:x.build for m,x in arms.items()},stages=stages,updates=updates,rank_audits=ranks)
if __name__=='__main__':
 seed=int(sys.argv[1]);n=int(sys.argv[2]);regime=sys.argv[3];c=int(sys.argv[4]);x=run(seed,n,regime,c);(P/f'result_{seed}.json').write_text(json.dumps(x,indent=2)+'\n');print('done',seed,flush=True)
