"""Actual source-qualified page transport across fresh worlds/local churn.
Only transport length/digest retained in experimental logs, no payload copy.
Actual source gate remains original. Replacement wire is hypothetical.
"""
from pathlib import Path
from time import perf_counter_ns
from collections import Counter
from hashlib import sha256
from math import gcd
from functools import reduce
import json,sys,resource,random,zlib
import numpy as np
from ..purple_integer_issued_query_jan01.world import make
from ..purple_incremental_factor_jan01.world import schedule
from ..purple_shared_basis_jan01.codec import Policy,LATTICE,shape
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.certificate import validate_issue
from ..purple_integer_residual_jan01.decoder import Layout,Q
from ..purple_vector_lattice_jan01.decode import words
from .transport import candidates,restore as restore_adic
from ..purple_geometric_bitplanes_jan01.audit import derive
P=Path(__file__).parent
DEV=((27301,48,'repeated',24),(27303,96,'correlated',48),(27307,128,'unstructured',64))
HELD=((27341,48,'repeated',24),(27343,96,'correlated',48),(27347,128,'unstructured',64))
OVERHEAD=5 # explicit codec kind + original payload length
M_VERSION=16 # conservative carrier version header if any compressed payload

def timed(fn):t=perf_counter_ns();x=fn();return x,(perf_counter_ns()-t)/1e6
class Arm:
 def __init__(self,seed,n,regime,c,carrier):
  self.owner,self.f,self.p,self.r=make(seed,n,regime,c);self.body=Body.open(self.owner,Policy(('sense',),seed,carrier,True,lattice_bits=40),4<<20,cache_budget=448<<10 if carrier=='geo'else 0,pair_budget=0,share_metadata=True);self.g=self.body.gate;self.seen={};self.rows=[];self.corruption=[];self.carrier=carrier;self.seed=seed;self.rng=random.Random(seed)
 def page(self,p,phase):
  if p.seal in self.seen:return self.seen[p.seal]
  policy=self.g.policy;d=self.g.issued.memory.templates;(e,opts,meta,enc),total=timed(lambda:candidates(p,policy,d));dec={};sizes={k:len(v)+(0 if k=='original'else OVERHEAD)for k,v in opts.items()};hashes={}
  for k,v in opts.items():
   q,dec[k]=timed(lambda:restore_adic(e,v,policy,d) if k.startswith("adic") else e.restore(k,v,policy,d));assert q==p;hashes[k]=sha256(v).hexdigest()
  generic=min((sizes[k],k)for k in sizes if k in('original','generic'));strict=min((sizes[k],k)for k in sizes if not k.startswith("adic"));best=min((sizes[k],k)for k in sizes)
  fixed=min((sizes[k],k)for k in sizes if not k.startswith('adic') or k=='adic8');row=dict(fixed8_best=fixed,phase=phase,seal=p.seal,carrier=self.carrier,width=p.width,mode=p.mode,slots=len(p.slots),facets=sum(s.mask.bit_count()for s in p.slots),original=len(p.payload),sizes=sizes,sha=hashes,meta=meta,encode_ms={k:v/1e6 for k,v in enc.items()},decode_ms=dec,total_ms=total,generic_best=generic,strict_best=strict,best=best,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  if p.mode==LATTICE:
   n=e.lattice(policy);y=words(p.payload,p.width if policy.carrier=='geo'else 2*n);row['words']=len(y);row['gcd']=reduce(gcd,(abs(int(v))for v in y),0);row['active']=n
   if self.carrier=='geo':
    l=e.layout(policy);_,_,bits=p.metadata(policy);ss=shape(p.slots,bits);a,inv,_=self.g.cache.get(ss,p.width,policy.seed);z=np.rint((inv@(y.astype(float)/(np.sqrt(p.width)*Q)))*Q).astype(np.int64);assert np.array_equal(l.forward_int(z),y);r,ms=timed(lambda:derive(l,z));assert np.array_equal(r,y%8);row['independent_math_audit_ms']=ms
   # Only first page per kind for corruption probes; never retained numeric.
   if not self.corruption:
    for kind,raw in opts.items():
     if kind=='original':continue
     denied=benign=0
     for i in self.rng.sample(range(8*len(raw)),min(16,8*len(raw))):
      b=bytearray(raw);b[i//8]^=1<<(i%8)
      try:q=restore_adic(e,bytes(b),policy,d) if kind.startswith('adic') else e.restore(kind,bytes(b),policy,d)
      except (ValueError,TypeError,AttributeError,IndexError,OverflowError,zlib.error):denied+=1;continue
      assert q==p,'corrupted transport admitted different page';benign+=1
     self.corruption.append(dict(kind=kind,denied=denied,benign=benign,wrong=0))
  self.seen[p.seal]=row;self.rows.append(row);return row
 def generation(self,phase):
  x=self.g.issued;validate_issue(x);before=len(self.seen);rows=[self.page(p,phase)for p in x.pages];base=sum(r['original']for r in rows)
  def choose(label):
   payload=sum(r[label][0]for r in rows);mode=Counter(r[label][1]for r in rows);payload+=M_VERSION if any(k!='original'for k in mode)else 0
   return (base,{'original':len(rows)})if payload>=base else(payload,dict(mode))
  gen,gm=choose('generic_best');strict,sm=choose('strict_best');allnew,am=choose('best');fixed,fm=choose('fixed8_best');a=self.g.allocation();return dict(phase=phase,epoch=x.epoch,generation=x.generation,source=x.source_seal,pages=len(rows),new_pages=len(self.seen)-before,original_payload=base,generic_payload=gen,w44_geo_payload=strict,best_payload=allnew,fixed8_payload=fixed,fixed8_methods=fm,hypothetical_fixed8_combined=a['combined']-base+fixed,combined=a['combined'],hypothetical_generic_combined=a['combined']-base+gen,hypothetical_w44_combined=a['combined']-base+strict,hypothetical_best_combined=a['combined']-base+allnew,actual_m_wire=a['m_wire'],methods=am,w44_methods=sm,generic_methods=gm)
def run(seed,n,regime,c,churn):
 arms={m:Arm(seed,n,regime,c,m)for m in('flat','geo')};a,b=arms.values();stages=[];updates=[]
 def parity():
  assert a.owner.dumps()==b.owner.dumps();x=a.g.issued;y=b.g.issued;assert x.epoch==y.epoch and x.source_seal==y.source_seal and set(x.memory._index)==set(y.memory._index);keys=tuple(sorted(x.memory._index));out1=x.read_batch(keys);out2=y.read_batch(keys);assert out1==out2 and all(s=='recovered'for s,_ in out1)
 def check(phase):
  parity();z={m:q.generation(phase)for m,q in arms.items()};stages.append(z);print(seed,phase,{m:(v['original_payload'],v['generic_payload'],v['best_payload'],v['methods'])for m,v in z.items()},flush=True)
 check('initial')
 if churn:
  for name,k,ops in schedule(a.f,a.p,a.r):
   u={}
   for m,q in arms.items():
    old=q.g.issued;prior=len(q.owner._journal);change=q.body.write(ops);assert change.status=='source_and_memory_current'and not old.current()and len(q.owner._journal)-prior==len(ops);u[m]=dict(source=q.g.issued.source_seal,epoch=q.g.issued.epoch,writes=len(ops))
   updates.append(dict(phase=name,arms=u));check(name)
 return dict(seed=seed,n=n,regime=regime,context_size=c,status='complete',preregistered='exact original page transport only, fixed strong generic, geometric mod4/mod8 and 2-adic modular image basis planes1/2/3/4/6/8; primary fixed8 frozen after separate 34-page dev, adaptive min diagnostic only, no raw duplicate or source change; same metadata/format overhead',stages=stages,updates=updates,rows={m:q.rows for m,q in arms.items()},corruption={m:q.corruption for m,q in arms.items()})
if __name__=='__main__':
 seed=int(sys.argv[1]);n=int(sys.argv[2]);regime=sys.argv[3];c=int(sys.argv[4]);churn=bool(int(sys.argv[5]));d=run(seed,n,regime,c,churn);(P/f'result_{seed}.json').write_text(json.dumps(d,indent=2)+'\n');print('done',seed,flush=True)
