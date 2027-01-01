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
from ..purple_cached_adic_transport_jan01.benchmark import Arm as V3Arm
from ..purple_native_adic_plan_jan01.benchmark import Arm as V4Arm
from ..purple_native_adic_compile_jan01.benchmark import Arm as V5Arm
from ..purple_direct_transport_jan01.benchmark import Arm as V2Arm
from ..purple_direct_transport_jan01.gate import inventory as inventory_v2
from ..purple_transport_memory_jan01.gate import inventory as inventory_v1
from ..purple_transport_memory_jan01.test_transport import raw_count,original_wire
from ..purple_cached_adic_transport_jan01.gate import inventory as inventory_v3
from .gate import TransportGate,inventory
from .read import Reader,TOTAL
from ..purple_native_adic_compile_jan01 import compiler
from . import encoder,restore
from ..purple_vector_lattice_jan01.decode import words
from ..purple_cached_adic_transport_jan01 import basis
from ..purple_shared_basis_jan01.codec import LATTICE
from ..purple_geometric_bitplanes_jan01.transport import Envelope
from hashlib import sha256
P=Path(__file__).parent
V3=('adic_uncached','adic_packed192','adic_zlib128','adic_zlib192','adic_zlib256')
NATIVE=('native_zlib192','native_zlib256')
COMPILE=('compile_zlib192','compile_zlib256')
SOURCE=('source_encoder192','source_native192')
CONTROLS=('stock_flat','original_flat','original_geo_full','original_geo32','v2_flat_direct','v2_geo_bitset','v2_geo_bitset_full')
MODES=CONTROLS+('adic_zlib192','native_zlib192','compile_zlib192')+SOURCE
HELD=((27741,48,'repeated',24),(27743,96,'correlated',48),(27747,128,'unstructured',64))
class Arm(V5Arm):
 def __init__(self,m,seed,n,regime,c,cap=4<<20):
  self.source_arm=m in SOURCE
  if not self.source_arm:super().__init__(m,seed,n,regime,c,cap);return
  self.compiled=True;self.native=True;self.v3=True;self.v2=True;self.mode=m;self.owner,self.f,self.p,self.r=make(seed,n,regime,c);self.reader=None;self.closure=None;self.stats=Counter();t=perf_counter();self.geo=True;self.transport=True
  pol=Policy(('sense',),seed,'geo',True,lattice_bits=40);reserve=192<<10;mode='native'if m=='source_native192'else'python'
  self.g=TransportGate(self.owner,pol,cap,'adic',cache_budget=TOTAL-reserve,pair_budget=0,share_metadata=True,read_mode='cached',basis_budget=reserve,basis_storage='zlib',restore_mode=mode);self.reader=Reader(self.g,32);self.build=(perf_counter()-t)*1e3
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
def run(seed,n,regime,c,short=False,modes=None):
 modes=MODES if modes is None else tuple(modes);arms={m:Arm(m,seed,n,regime,c)for m in modes};ref=arms['original_geo_full'];rng=random.Random(seed);stages=[];updates=[];audit=[];layout_audits={};page_audits={}
 def parity(name):
  assert all(q.owner.dumps()==ref.owner.dumps()and q.g.issued.source_seal==ref.g.issued.source_seal and q.g.issued.epoch==ref.g.issued.epoch for q in arms.values());base={m:arms[m].g.issued.memory.wire()for m in ('original_flat','original_geo_full')};t=perf_counter_ns();num=0
  for m,q in arms.items():
   if m=='stock_flat':continue
   x=q.g.issued;other=arms['original_geo_full'if q.geo else'original_flat'].g.issued;assert x.generation==other.generation
   if q.transport:
    (inventory if q.source_arm else inventory_v3 if q.v3 else inventory_v2 if q.v2 else inventory_v1)(x.memory,x.root,x.count,q.g._page_pins);assert original_wire(x)==base['original_geo_full'if q.geo else'original_flat'];num+=1
    if q.v3:assert x.memory.wire()==arms['adic_zlib192'].g.issued.memory.wire()
   else:validate_issue(x);assert x.memory.wire()==base['original_geo_full'if q.geo else'original_flat']
  audit.append(dict(phase=name,restored_memories=num,ms=(perf_counter_ns()-t)/1e6))
 def audit_layouts(name):
  x=ref.g.issued
  for p in x.pages:
   if p.mode!=LATTICE:continue
   l=Envelope.from_page(p,x.memory.policy,x.memory.templates).layout(x.memory.policy);sig=l.pin().hex()
   if sig in layout_audits:continue
   a=perf_counter_ns();native=compiler.compile(l,8);ns=perf_counter_ns()-a;a=perf_counter_ns();orig=basis.compile(l,8);ps=perf_counter_ns()-a;assert native==orig,'exact all-layout compiler byte/rank/pin parity'
   layout_audits[sig]=dict(phase=name,epoch=x.epoch,width=l.width,columns=l.r,ranks=native.ranks,plan_bytes=len(native.raw),plan_sha256=sha256(native.raw).hexdigest(),plan_pin=native.pin.hex(),native_ns=ns,python_ns=ps,work_bound=compiler.work_bound(l,8))
 def audit_pages(name):
  x=ref.g.issued
  for p in x.pages:
   if p.mode!=LATTICE or p.seal in page_audits:continue
   e=Envelope.from_page(p,x.memory.policy,x.memory.templates);l=e.layout(x.memory.policy);y=words(p.payload,p.width)
   a=perf_counter_ns();native=encoder.encode_fixed(l,y);ns=perf_counter_ns()-a;a=perf_counter_ns();orig=basis.encode_fixed(l,y);ps=perf_counter_ns()-a;assert native==orig,'exact all-page native descriptor/full packet parity'
   a=perf_counter_ns();restored=restore.candidate(e,native,x.memory.policy,x.memory.templates);rs=perf_counter_ns()-a;assert restored==p,'independent original canonical Page bytes/seal'
   page_audits[p.seal]=dict(phase=name,epoch=x.epoch,width=l.width,columns=l.r,packet_bytes=len(native),packet_sha256=sha256(native).hexdigest(),native_encode_ns=ns,python_encode_ns=ps,native_restore_ns=rs)
 def query(name,groups,cold=False):
  if cold:
   for q in arms.values():q.cold()
  parity(name);logs=[];times=Counter()
  for ks in groups:
   out={};ms={}
   for m in rng.sample(list(modes),len(modes)):
    t=perf_counter();out[m]=arms[m].read(ks);ms[m]=(perf_counter()-t)*1e3;times[m]+=ms[m]
   p=equal(arms,out,ks);logs.append(dict(n=len(ks),positive=p,negative=len(ks)-p,ms=ms))
  audit_layouts(name);audit_pages(name)
  stages.append(dict(phase=name,queries=logs,ms=dict(times),allocation={m:q.allocation()for m,q in arms.items()}));print(seed,name,{m:round(v,1)for m,v in times.items()},flush=True)
 x=ref.g.issued;allk=tuple(x.memory._index);hp=tuple(p.slots[0].key for p in sorted(x.pages,key=lambda p:-cheap_meta(p,x.memory.policy,()).r)[:3]);ids=list(ref.f);spare=key('spare',ref.p[ids[3]]);victim=key(ids[-1],ref.p[ids[-1]]);missing=key('spare',('lab','absent',7));query('cold16',[(k,)for k in rng.sample(allk,min(16,len(allk)))],True);query('hot1',[(hp[0],)]*32);query('hot3',[(hp[i%len(hp)],)for i in range(32)]);query('mixed16',[tuple(rng.sample(allk,min(16,len(allk))))for _ in range(4)])
 for i,(name,warm,ops) in enumerate(schedule(ref.f,ref.p,ref.r)):
  if short and i>3:break
  x=ref.g.issued;pg=x.pages[x.memory._index[warm]]if warm in x.memory._index else x.pages[0];query('warm:'+name,[tuple(s.key for s in pg.slots)]);u={m:arms[m].update(ops)for m in rng.sample(list(modes),len(modes))};updates.append(dict(phase=name,arms=u));parity('write:'+name);query('post:'+name,[(warm,spare,victim,missing),tuple(rng.sample(allk,min(4,len(allk))))]);print(seed,name,'writes',{m:round(v['ms'],1)for m,v in u.items()},flush=True)
 final=tuple(ref.g.issued.memory._index);query('complete_final',[final[i:i+128]for i in range(0,len(final),128)]);no_raw={m:raw_count(q.g)for m,q in arms.items()if q.transport};assert not any(no_raw.values());return dict(seed=seed,n=n,regime=regime,context_size=c,status='complete',short=short,modes=modes,build={m:q.build for m,q in arms.items()},stages=stages,updates=updates,independent_restored_audit=audit,independent_all_layout_byte_audit=layout_audits,independent_all_page_codec_audit=page_audits,no_raw_M_reachable=no_raw)
if __name__=='__main__':
 seed=int(sys.argv[1]);n=int(sys.argv[2]);regime=sys.argv[3];c=int(sys.argv[4]);d=run(seed,n,regime,c,bool(int(sys.argv[5]))if len(sys.argv)>5 else False,tuple(sys.argv[6:]) if len(sys.argv)>6 else None);(P/f'result_{seed}.json').write_text(json.dumps(d,indent=2)+'\n');print('done',seed,flush=True)
