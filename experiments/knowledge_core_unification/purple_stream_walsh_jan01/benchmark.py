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
from .read import StaticReader,AdaptiveReader
from .kernel import status as stream_status
P=Path(__file__).parent
ADAPT=('tier','stream_tier')
STREAM=('stream64','stream32','stream_tier')
PACKED=('packed64_pair0','packed32_pair0','tier',*STREAM)
MODES=('stock_flat','shared_flat','normal_full','native_full','native_cold',*PACKED)
GEO=MODES[2:]
HELD=((26541,48,'repeated',24),(26543,96,'correlated',48),(26547,128,'unstructured',64))
class Arm(TierArm):
 def __init__(self,m,seed,n,regime,c,threshold):
  if m not in STREAM:super().__init__(m,seed,n,regime,c,threshold);return
  self.mode=m;self.owner,self.f,self.p,self.r=make(seed,n,regime,c);self.reader=None;self.evidence=[];t=perf_counter();self.body=Body.open(self.owner,MPolicy(('sense',),seed,'geo',True,lattice_bits=40),4<<20,cache_budget=TOTAL,pair_budget=0,share_metadata=True);self.g=self.body.gate
  self.reader=AdaptiveReader(self.g,Policy('tier',threshold['256'],threshold['512']))if m=='stream_tier'else StaticReader(self.g,32 if m=='stream32'else 64);self.reader.pool.common.observer=self.capture;self.build=(perf_counter()-t)*1e3
 def update(self,ops):
  h=tuple(self.reader.pool.common.history)if self.mode=='stream_tier'else None;r=super().update(ops)
  if self.mode=='stream_tier':assert tuple(self.reader.pool.common.history)==h
  return r

def run(seed,n,regime,c):
 dev=json.loads((P/'development.json').read_bytes());assert seed not in {x[0]for x in dev['dev']};threshold=json.loads((P.parent/'purple_adaptive_precision_jan01'/'development.json').read_bytes())['thresholds'];arms={m:Arm(m,seed,n,regime,c,threshold)for m in MODES};ref=arms['normal_full'];rng=random.Random(seed);stages=[];updates=[];rank_seen=set();ranks=[dict(phase='initial',**audit_current(ref.g.issued,rank_seen))];print(seed,'built',[(m,round(x.build))for m,x in arms.items()],flush=True)
 def parity():
  assert all(x.owner.dumps()==ref.owner.dumps()and x.g.issued.source_seal==ref.g.issued.source_seal and x.g.issued.epoch==ref.g.issued.epoch for x in arms.values());assert all(arms[m].g.issued.generation==ref.g.issued.generation for m in GEO);[validate_issue(x.g.issued)for m,x in arms.items()if m!='stock_flat']
 def query(name,groups,cold=False):
  if cold:
   for x in arms.values():x.cold()
  times=Counter();logs=[];parity();prior={m:dict(x.g.cache.stats)for m,x in arms.items()if hasattr(x.g,'cache')}
  for ks in groups:
   out={};ms={}
   for m in rng.sample(list(MODES),len(MODES)):
    x=arms[m];o,t=timed(lambda:x.read(ks));ms[m]=t;out[m]=o;times[m]+=t
   pos=equal(arms,out,ks);logs.append(dict(n=len(ks),positive=pos,negative=len(ks)-pos,ms=ms))
  delta={m:{k:v-prior[m].get(k,0)for k,v in x.g.cache.stats.items()}for m,x in arms.items()if m in prior}
  allocation={m:x.allocation()for m,x in arms.items()};stages.append(dict(phase=name,queries=logs,ms=dict(times),delta=delta,allocation=allocation));print(seed,name,{m:round(v,1)for m,v in times.items()},{m:{k:delta[m].get(k,0)for k in('hits','builds','tier_downgrades','tier_upgrades','tier_bypass','tier_transition_refused')}for m in PACKED},flush=True)
 def high(x):return tuple(p.slots[0].key for p in sorted(x.pages,key=lambda p:(-cheap_meta(p,x.memory.policy,tuple(s.key for s in p.slots)).r,p.seal))[:8])
 def cycle(h,n):return [(h[i%len(h)],)for i in range(n)]
 def skew(h,n):return [(rng.choice(h[:min(2,len(h))]if rng.random()<.8 else h),)for _ in range(n)]
 x=ref.g.issued;allk=tuple(x.memory._index);hp=high(x);parity();query('cold_random16',[(k,)for k in rng.sample(allk,min(16,len(allk)))],True)
 query('single_A',cycle(hp[:1],64));query('hot2',cycle(hp[:2],64));query('hot3',cycle(hp[:3],64));query('overflow8',cycle(hp,64));query('skew8',skew(hp,64));query('return_single_A',cycle(hp[:1],96));query('shift_single_B',cycle(hp[-1:],64))
 query('mixed16', [tuple(rng.sample(allk,min(16,len(allk))))for _ in range(8)])
 ids=list(ref.f);missing=key('spare',('lab','absent',7));spare=key('spare',ref.p[ids[3]]);victim=key(ids[-1],ref.p[ids[-1]])
 for i,(name,warm,ops) in enumerate(schedule(ref.f,ref.p,ref.r)):
  x=ref.g.issued;pg=x.pages[x.memory._index[warm]]if warm in x.memory._index else x.pages[0];ks=tuple(s.key for s in pg.slots);query('warm:'+name,[ks]);u={m:arms[m].update(ops)for m in rng.sample(list(MODES),len(MODES))};updates.append(dict(phase=name,arms=u));parity();ranks.append(dict(phase=name,**audit_current(ref.g.issued,rank_seen)));query('post:'+name,[(warm,spare,victim,missing),tuple(rng.sample(allk,min(4,len(allk))))])
  if i%4==3:
   hp=high(ref.g.issued);query('recurrent:'+name,skew(hp,8));print(seed,name,'writes',{m:round(v['ms'],1)for m,v in u.items()},flush=True)
 final=tuple(ref.g.issued.memory._index);query('post_churn_hot3',cycle(high(ref.g.issued)[:3],64));query('complete_final',[final[i:i+128]for i in range(0,len(final),128)])
 audits={m:(audit_packed(arms[m].evidence)if m in PACKED else audit_gram(arms[m].evidence))for m in ('native_full',*PACKED)};assert all(audits[m]['verified']==len(arms[m].evidence)for m in audits)
 return dict(seed=seed,n=n,regime=regime,context_size=c,status='complete',stream_library=stream_status(),preregistered='fixed Python/native candidate precision64/32 and W38 tier matched, independent Python final proof always; no held outcomes or phase resets except initial; source writes once; fixed dev thresholds',thresholds=threshold,build={m:x.build for m,x in arms.items()},stages=stages,updates=updates,rank_audits=ranks,witnesses={m:arms[m].evidence for m in audits},audits=audits)
if __name__=='__main__':
 seed=int(sys.argv[1]);n=int(sys.argv[2]);regime=sys.argv[3];c=int(sys.argv[4]);x=run(seed,n,regime,c);(P/f'result_{seed}.json').write_text(json.dumps(x,indent=2)+'\n');print('done',seed,flush=True)
