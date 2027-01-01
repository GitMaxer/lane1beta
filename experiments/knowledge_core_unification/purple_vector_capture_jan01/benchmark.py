"""Fresh preregistered sequential workload shift, no phase reset except cold.
All output/source/provenance parity checked against strongest flat/full arms.
"""
from pathlib import Path
from time import perf_counter
from collections import Counter
import json,sys,resource,random
from ..hkb.hybrid_benchmark import key
from ..purple_integer_issued_query_jan01.world import make
from ..purple_persistent_shared_jan01.body import Body
from ..purple_shared_basis_jan01.codec import Policy as MPolicy
from ..purple_packed_factor_jan01.benchmark import Arm as Prior,equal,timed
from ..purple_pooled_geometry_jan01.read import cheap_meta
from ..purple_persistent_shared_jan01.certificate import validate_issue
from ..purple_krylov_residual_jan01.rank_audit import audit_current
from ..purple_incremental_factor_jan01.world import schedule
from ..purple_derived_gram_jan01.audit import verify as audit_gram
from ..purple_packed_factor_jan01.audit import verify as audit_packed
from ..purple_adaptive_precision_jan01.cache import Policy,TOTAL,WORK
from ..purple_adaptive_precision_jan01.benchmark import Arm as TierArm
from ..purple_adaptive_precision_jan01.read import Reader
from ..purple_stream_walsh_jan01.benchmark import Arm as StreamArm
from ..purple_stream_walsh_jan01.kernel import status as stream_status
from ..purple_vector_lattice_jan01.benchmark import Arm as VectorArm
from ..purple_vector_lattice_jan01.read import Geo,Flat
from .write import Writer
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_compact_sole_jan01.heap_probe import retained
P=Path(__file__).parent
WRITER_GEO=('geo64_writer_vec','geo32_writer_vec','geo32_writer_ordinary')
WRITER_FLAT=('flat_writer_vec','flat_writer_sorted','flat_writer_ordinary')
WRITERS=(*WRITER_GEO,*WRITER_FLAT)
PACKED=('stream64','stream32','geo64_vec','geo32_vec',*WRITER_GEO)
MODES=('stock_flat','shared_flat','normal_full','native_full','native_cold',*PACKED,'flat_vec',*WRITER_FLAT)
FLATS=('shared_flat','flat_vec',*WRITER_FLAT)
GEO=tuple(m for m in MODES if m not in ('stock_flat',*FLATS))
HELD=((26841,48,'repeated',24),(26843,96,'correlated',48),(26847,128,'unstructured',64))
class Arm(VectorArm):
 def __init__(self,m,seed,n,regime,c,threshold):
  if m not in WRITERS:super().__init__(m,seed,n,regime,c,threshold);return
  self.mode=m;self.owner,self.f,self.p,self.r=make(seed,n,regime,c);self.reader=None;self.evidence=[];t=perf_counter();geo=m in WRITER_GEO;self.body=Body.open(self.owner,MPolicy(('sense',),seed,'geo'if geo else'flat',True,lattice_bits=40),4<<20,cache_budget=TOTAL if geo else 0,pair_budget=0,share_metadata=True);self.g=self.body.gate
  self.reader=Geo(self.g,32 if '32'in m else 64,'vector')if geo else Flat(self.g,'vector');mode='vector'if m.endswith('vec')else'sorted'if m.endswith('sorted')else'ordinary';self.writer=Writer(self.body,mode)
  if geo:self.reader.pool.common.observer=self.capture
  self.build=(perf_counter()-t)*1e3
 def cold(self):
  if self.mode not in WRITER_FLAT:return super().cold()
  c=self.g.cache
  if hasattr(c,'entries'):c.entries.clear();c.bytes=0
 def update(self,ops):
  if self.mode not in WRITERS:return super().update(ops)
  old=self.g.issued;n=len(self.owner._journal);pins={id(p):p.seal for p in old.pages};c=self.g.cache;before=dict(c.stats);wprior=dict(self.writer.stats);t=perf_counter()
  if self.mode in WRITER_GEO:
   self.reader.before_source()
   try:change=self.writer.write(ops)
   finally:self.reader.after_source()
  else:change=self.writer.write(ops)
  ms=(perf_counter()-t)*1e3;assert change.status=='source_and_memory_current'and not old.current()and self.g.issued.current()and len(self.owner._journal)-n==len(ops);delta={k:v-before.get(k,0)for k,v in c.stats.items()};wd={k:v-wprior.get(k,0)for k,v in self.writer.stats.items()};assert wd['commit_calls']==1 and wd['issue_calls']==1
  assert all(s=='stale_or_pending'for s,_ in self.reader.read_batch(old,(tuple(old.memory._index)[0],)))
  new=self.g.issued;unchanged=[p for p in new.pages if id(p)in pins];assert all(p.seal==pins[id(p)]and self.g._page_pins[id(p)][0]is p and self.g._page_pins[id(p)][1]==p.seal for p in unchanged)
  return dict(ms=ms,writes=len(ops),epoch=new.epoch,source=new.source_seal,generation=new.generation,old_generation=old.generation,unchanged_pages=len(unchanged),pages=len(new.pages),metrics=dict(new.metrics),delta=delta,writer_delta=wd)
 def allocation(self):
  if self.mode not in WRITERS:return super().allocation()
  if self.mode in WRITER_GEO:
   a=super().allocation();a['writer']=self.writer.accounting();a['writer_heap']=heap((self.writer.stats,self.writer.mode))+1024;a['retained']=retained(self.g,self.body,self.reader,self.writer);return a
  a=self.g.allocation();return dict(combined=a['combined'],source=a['total'],m_wire=a['m_wire'],slots=a['slots'],pages=a['pages'],cache=self.reader.accounting(),geometry_bytes=0,actual_aux_heap=heap((self.reader.stats,self.reader.mode,self.writer.stats,self.writer.mode))+2048,retained=retained(self.g,self.body,self.reader,self.writer),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,observer_log_heap=0,observer_records=0,writer=self.writer.accounting())

def run(seed,n,regime,c):
 dev=json.loads((P/'development.json').read_bytes());assert seed not in {x[0]for x in dev['dev']};threshold=json.loads((P.parent/'purple_adaptive_precision_jan01'/'development.json').read_bytes())['thresholds'];arms={m:Arm(m,seed,n,regime,c,threshold)for m in MODES};ref=arms['normal_full'];rng=random.Random(seed);stages=[];updates=[];rank_seen=set();ranks=[dict(phase='initial',**audit_current(ref.g.issued,rank_seen))];print(seed,'built',[(m,round(x.build))for m,x in arms.items()],flush=True)
 def parity():
  assert all(x.owner.dumps()==ref.owner.dumps()and x.g.issued.source_seal==ref.g.issued.source_seal and x.g.issued.epoch==ref.g.issued.epoch for x in arms.values());assert all(arms[m].g.issued.generation==ref.g.issued.generation and arms[m].g.issued.memory.wire()==ref.g.issued.memory.wire()for m in GEO);assert all(arms[m].g.issued.generation==arms['shared_flat'].g.issued.generation and arms[m].g.issued.memory.wire()==arms['shared_flat'].g.issued.memory.wire()for m in FLATS);[validate_issue(x.g.issued)for m,x in arms.items()if m!='stock_flat']
 def query(name,groups,cold=False):
  if cold:
   for x in arms.values():x.cold()
  times=Counter();logs=[];parity();prior={m:dict(x.g.cache.stats)for m,x in arms.items()if hasattr(x.g,'cache')};prior_reader={m:dict(x.reader.stats)for m,x in arms.items()if x.reader is not None}
  for ks in groups:
   out={};ms={}
   for m in rng.sample(list(MODES),len(MODES)):
    x=arms[m];o,t=timed(lambda:x.read(ks));ms[m]=t;out[m]=o;times[m]+=t
   pos=equal(arms,out,ks);logs.append(dict(n=len(ks),positive=pos,negative=len(ks)-pos,ms=ms))
  delta={m:{k:v-prior[m].get(k,0)for k,v in x.g.cache.stats.items()}for m,x in arms.items()if m in prior}
  allocation={m:x.allocation()for m,x in arms.items()};reader_delta={m:{k:v-prior_reader[m].get(k,0)for k,v in x.reader.stats.items()}for m,x in arms.items()if m in prior_reader};stages.append(dict(phase=name,queries=logs,ms=dict(times),delta=delta,reader_delta=reader_delta,allocation=allocation));print(seed,name,{m:round(v,1)for m,v in times.items()},{m:{k:delta[m].get(k,0)for k in('hits','builds','tier_downgrades','tier_upgrades','tier_bypass','tier_transition_refused')}for m in PACKED},flush=True)
 def high(x):return tuple(p.slots[0].key for p in sorted(x.pages,key=lambda p:(-cheap_meta(p,x.memory.policy,tuple(s.key for s in p.slots)).r,p.seal))[:8])
 def cycle(h,n):return [(h[i%len(h)],)for i in range(n)]
 def skew(h,n):return [(rng.choice(h[:min(2,len(h))]if rng.random()<.8 else h),)for _ in range(n)]
 x=ref.g.issued;allk=tuple(x.memory._index);hp=high(x);parity();query('cold_random16',[(k,)for k in rng.sample(allk,min(16,len(allk)))],True)
 query('hot_single',cycle(hp[:1],16));query('hot3',cycle(hp[:3],16));query('mixed16', [tuple(rng.sample(allk,min(16,len(allk))))for _ in range(4)])
 ids=list(ref.f);missing=key('spare',('lab','absent',7));spare=key('spare',ref.p[ids[3]]);victim=key(ids[-1],ref.p[ids[-1]])
 for i,(name,warm,ops) in enumerate(schedule(ref.f,ref.p,ref.r)):
  x=ref.g.issued;pg=x.pages[x.memory._index[warm]]if warm in x.memory._index else x.pages[0];ks=tuple(s.key for s in pg.slots);query('warm:'+name,[ks]);u={m:arms[m].update(ops)for m in rng.sample(list(MODES),len(MODES))};updates.append(dict(phase=name,arms=u));parity();ranks.append(dict(phase=name,**audit_current(ref.g.issued,rank_seen)));query('post:'+name,[(warm,spare,victim,missing),tuple(rng.sample(allk,min(4,len(allk))))])
  if i%4==3:
   hp=high(ref.g.issued);query('recurrent:'+name,skew(hp,8));print(seed,name,'writes',{m:round(v['ms'],1)for m,v in u.items()},flush=True)
 final=tuple(ref.g.issued.memory._index);query('post_churn_hot3',cycle(high(ref.g.issued)[:3],16));query('complete_final',[final[i:i+128]for i in range(0,len(final),128)])
 audits={m:(audit_packed(arms[m].evidence)if m in PACKED else audit_gram(arms[m].evidence))for m in ('native_full',*PACKED)};assert all(audits[m]['verified']==len(arms[m].evidence)for m in audits)
 return dict(seed=seed,n=n,regime=regime,context_size=c,status='complete',stream_library=stream_status(),preregistered='fixed actual source writer vector/sorted/ordinary wrapper and original gate controls, exact same current memory bytes across each carrier, source commit once and existing issue verifier, fair geo32/64 and flat; no held outcome',thresholds=threshold,build={m:x.build for m,x in arms.items()},stages=stages,updates=updates,rank_audits=ranks,witnesses={m:arms[m].evidence for m in audits},audits=audits)
if __name__=='__main__':
 seed=int(sys.argv[1]);n=int(sys.argv[2]);regime=sys.argv[3];c=int(sys.argv[4]);x=run(seed,n,regime,c);(P/f'result_{seed}.json').write_text(json.dumps(x,indent=2)+'\n');print('done',seed,flush=True)
