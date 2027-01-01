"""Actual current source proof dictionary vs strongest ordinary compressed canonical wire.
Opaque compressed bytes are ephemeral local controls; publish measurements only.
"""
from pathlib import Path
from time import perf_counter
from dataclasses import replace
from collections import Counter
from hashlib import sha256
import json,sys,resource,random,statistics,tracemalloc,gc,copy
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import encode,decode
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request
from ..purple_hkb_fast_tape_jan01.law import rebind
from ..purple_hkb_delta_issuance_jan01.issuance import Revoke
from ..purple_shared_law_jan01.benchmark import Arm,prefix_ops,target_ops
from ..purple_shared_law_jan01.exchange import issue as baseline,binding
from ..purple_shared_law_cache_jan01.cache import MetadataCache
from ..purple_multilaw_batch_jan01.exchange import issue as mixed,verify as mixed_verify,split as mixed_split,MAX_WIRE
from ..purple_multilaw_batch_jan01.benchmark import grouped,timed
from .wire import issue,verify,pack,unpack,split,_Intern,KINDS
from .compression import MODES,frame,expand
P=Path(__file__).parent

def compression_panel(raw,packed,reps=3):
 out={}
 for name,data in [('canonical',raw),('dictionary',packed)]:
  out[name]={}
  for mode in MODES:
   et=[];dt=[];size=None
   for _ in range(reps):
    z,t=timed(lambda:frame(data,mode));et.append(t);y,t=timed(lambda:expand(z));dt.append(t);assert y==data;size=len(z);del z,y
   out[name][mode]=dict(bytes=size,encode_ms=statistics.median(et),decode_ms=statistics.median(dt),encode_max_ms=max(et),decode_max_ms=max(dt),framing=40)
 return out

def fuzz(packed,c,laws,q,seed):
 rng=random.Random(seed);d=decode(packed,MAX_WIRE);cases=[];base=unpack(packed)
 for i in range(120):
  x=copy.deepcopy(d);r=x['rows'][rng.randrange(len(x['rows']))];mode=i%12
  if mode==0:r['factual']=-1
  elif mode==1:r['yellow']['typed_target']=True
  elif mode==2:r['factual']=len(x['tables']['factual'])
  elif mode==3:
   k=rng.choice([z for z in KINDS if x['tables'][z]]);x['tables'][k][rng.randrange(len(x['tables'][k]))][0]='0'*64
  elif mode==4:
   k=rng.choice([z for z in KINDS if x['tables'][z]]);x['tables'][k].append(copy.deepcopy(x['tables'][k][0]))
  elif mode==5:
   k=rng.choice([z for z in KINDS if x['tables'][z]]);x['tables'][k].pop(rng.randrange(len(x['tables'][k])))
  elif mode==6:r['result']['source_pins']=[True]
  elif mode==7:r['yellow']['prefix_proofs']=[[0,[len(x['tables']['receipt'])]]]
  elif mode==8:r['blue']['source_authority']=True
  elif mode==9:x['original_bytes']+=1
  elif mode==10:x['original_sha']='f'*64
  else:
   if len(x['tables']['model'])>=2:r['model']=1-r['model']if r['model']in(0,1)else 1
   else:r['yellow']['execution_permitted']=True
  z=encode(x)
  if z==packed:continue
  try:u=unpack(z);structural=False
  except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):structural=True
  admitted=False if structural else verify(z,c,laws,q);assert not admitted,'malformed dictionary admitted';cases.append(dict(mode=mode,structural_refused=structural,actual_refused=not admitted))
 # A structurally well-formed re-packed forged original, with its own
 # correct local dictionary hashes, is still not actual source authority.
 attacks=[]
 for mode in ('missing_source_pins','foreign_owner','numeric_prediction'):
  x=decode(base,MAX_WIRE)
  if mode=='missing_source_pins':
   v=next(r for r in x['results']if r['result']['source_pins']or r['yellow']['prefix_proofs']);v['result']['source_pins']=[];v['yellow']['prefix_proofs']=[]
  elif mode=='foreign_owner':x['binding']['owner']='foreign-authority'
  else:
   r=x['results'][0];r['result']['weights']=[1.,0.,0.];r['blue']['weights']=[1.,0.,0.]
  raw=encode(x);z=pack(raw);assert unpack(z)==raw and raw!=base and not verify(z,c,laws,q);attacks.append(mode)
 # Deliberately controlled collision at intern table only; production SHA
 # is fixed, no configurable hash in public pack/unpack.
 t=_Intern(lambda k,r:'a'*64);t.add('address',['a'])
 try:t.add('address',['b']);raise AssertionError('hash collision accepted')
 except ValueError:pass
 return dict(mutated=len(cases),structural_refused=sum(x['structural_refused']for x in cases),actual_refused=sum(x['actual_refused']for x in cases),rehashed_forged_original_refused=attacks,controlled_hash_collision_refused=True)

def run(seed,fit,cal,held,kind):
 w=World(seed);samples=w.held[:max(held,32)];o=KnowledgeBody('dictionary-law-'+str(seed),[i for s in w.fit[:fit]+w.cal[:cal]+samples for i in s.ids],SCHEMA,deep_limit=2048)
 w.install(o,w.fit[:fit],(0,1,2),'fit');w.install(o,w.cal[:cal],(0,1,2),'cal');raw=o.dumps();del o
 modes=('shared_integer',)if kind=='known'else('stock_flat','shared_integer');arms={}
 for m in modes:arms[m]=Arm(m,raw,seed);print(seed,'built',m,flush=True)
 ref=arms[modes[0]];fr=ref.fit(seed,(8,17));print(seed,'trained',fr['admitted'],flush=True)
 if not ref.laws:return dict(seed=seed,status='unqualified',fit=fr,kind=kind)
 for m,x in arms.items():
  if m!=modes[0]:x.qualify_same(ref)
 caches={m:MetadataCache(x.a,512<<10)for m,x in arms.items()};updates=[];rows=[];rng=random.Random(seed)
 def tx(name,fn):
  r={}
  for m,x in arms.items():
   ops=fn(x);n=len(x.owner._journal);change,ms=timed(lambda:caches[m].transact(ops));assert change.status=='source_and_memory_current'and len(x.owner._journal)-n==len(ops);r[m]=dict(ms=ms,writes=len(ops),binding=binding(x.g))
  updates.append(dict(phase=name,arms=r))
 def qs(n,overlap=1.,features=(8,17)):
  if len(features)!=2:return tuple((request(s),f)for s in samples[:n]for f in features)
  k=int(n*overlap);left=samples[:n];right=samples[:k]+samples[n:n+n-k];return tuple((request(s),features[0])for s in left)+tuple((request(s),features[1])for s in right)
 def capture(m,q,phase,bench=True):
  x=arms[m];c=caches[m];laws={f:x.laws.get(f)for f in grouped(q)};(raw,geo),base_ms=timed(lambda:mixed(c,laws,q));packed,pack_ms=timed(lambda:pack(raw));expanded,unpack_ms=timed(lambda:unpack(packed));assert expanded==raw;legacy=split(packed);assert legacy==mixed_split(raw);assert all(legacy[f]==baseline(x.a,laws[f],z)for f,z in grouped(q).items())
  # Independent actual verification for both current canonical and packed
  # transparent representations; packet structure/hash alone never admits.
  order=rng.sample(('canonical','dictionary'),2);verify_ms={}
  for p in order:
   fn=(lambda:mixed_verify(raw,c,laws,q))if p=='canonical'else(lambda:verify(packed,c,laws,q));ok,verify_ms[p]=timed(fn);assert ok
  comp=compression_panel(raw,packed,3 if bench else 1);zmode=min(MODES,key=lambda k:comp['canonical'][k]['bytes']);z=frame(raw,zmode);ok,compressed_verify_ms=timed(lambda:mixed_verify(expand(z),c,laws,q));assert ok;z3=frame(raw,'zstd3'if 'zstd3'in MODES else'zlib6');ok,z3_verify_ms=timed(lambda:mixed_verify(expand(z3),c,laws,q));assert ok
  d=decode(packed,MAX_WIRE);rec=dict(phase=phase,mode=m,n=len(q),features=list(laws),canonical_bytes=len(raw),dictionary_bytes=len(packed),legacy_bytes=sum(map(len,legacy.values())),table_counts={k:len(v)for k,v in d['tables'].items()},source_geometry=geo,base_issue_ms=base_ms,pack_ms=pack_ms,unpack_ms=unpack_ms,verify_ms=verify_ms,ordinary_best_size_mode=zmode,ordinary_best_verify_ms=compressed_verify_ms,zstd3_verify_ms=z3_verify_ms,compression=comp,status={str(f):dict(Counter(r['result']['status']for r in json.loads(v)['results']))for f,v in legacy.items()},cache=c.accounting(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  if bench and len(q)==32:
   peaks={}
   for label,fn in [('pack',lambda:pack(raw)),('unpack',lambda:unpack(packed)),('zstd3_compress',lambda:frame(raw,'zstd3'if 'zstd3'in MODES else'zlib6')),('zstd3_expand',lambda:expand(z3))]:
    gc.collect();tracemalloc.start();base=tracemalloc.get_traced_memory()[0];v=fn();cur,peak=tracemalloc.get_traced_memory();tracemalloc.stop();peaks[label]=dict(peak_delta=peak-base,retained_delta=cur-base);del v
   rec['peak']=peaks
  rows.append(rec);(P/f'progress_{seed}.json').write_text(json.dumps(dict(seed=seed,status='in_progress',rows=rows,updates=updates),indent=2)+'\n');return packed,laws
 pops=tuple(op for s in samples for op in prefix_ops(s))
 for i in range(0,len(pops),60):tx('postfit_prefix',lambda x,i=i:pops[i:i+60])
 old={m:dict(x.laws)for m,x in arms.items()};assert all(l.current()for x in arms.values()for l in x.laws.values());fuzz_results={};prior={}
 for m in modes:
  for n in (4,16):
   for overlap in (0.,.5,1.):capture(m,qs(n,overlap),f'held_overlap_{overlap}',True)
  q=qs(16);p,l=capture(m,q,'held_fuzz_anchor',False);fuzz_results[m]=fuzz(p,caches[m],l,q,seed);prior[m]=(p,l,q);print(seed,m,'held/fuzz',fuzz_results[m],flush=True)
 # Actual acquisition/revision/revoke, old packed wire must fail even if
 # numeric M generation unchanged for another source operation.
 s=samples[0];tx('acquisition',lambda x:target_ops(s));
 for m in modes:
  p,l,q=prior[m];assert not verify(p,caches[m],l,q);capture(m,qs(4,features=(8,17,27)),'acquired',False)
 p=np.array(s.states[2][17]);state=dict(s.states[3]);state[17]=tuple(map(float,.8*p+.2*np.roll(p,1)));tx('revision',lambda x:target_ops(s,1,0,state));
 for m in modes:capture(m,qs(4),'revised',False)
 tx('revoke',lambda x:tuple(Revoke(_receipt(p))for p,r in x.owner._active.values()if r.event==s.tag+'-event-2'))
 for m,x in arms.items():
  capture(m,qs(4),'revoked',False)
  for f,l in old[m].items():x.laws[f]=rebind(l);assert x.laws[f].current()
  capture(m,qs(4),'explicit_rebind',False)
 s1=samples[1];writes=target_ops(s1)
 def aba(x):
  tmp=KnowledgeBody.loads(x.owner.dumps())
  for op in writes:tmp.write(op.packet,expected_prior=op.expected_prior)
  return writes+tuple(Revoke(_receipt(p))for p,r in tmp._active.values()if r.event==s1.tag+'-event-2')
 tx('transient_aba',aba)
 for m in modes:capture(m,qs(4),'aba',False)
 s2=samples[2];tx('partial_target',lambda x:target_ops(s2,states={17:s2.states[3][17]}))
 for m in modes:
  p,l=capture(m,tuple((request(s2),f)for f in (8,17)),'partial_target',False);z=json.loads(unpack(p))['results'];assert z[0]['result']['status']=='revoked_disputed_or_unknown_exception'and z[1]['result']['status']=='observed_fact'
 return dict(seed=seed,kind=kind,fit=fit,cal=cal,held=held,status='complete',fitting=fr,rows=rows,updates=updates,fuzz=fuzz_results,compression='local opaque bytes not retained or published')
if __name__=='__main__':
 seed,fit,cal,held=map(int,sys.argv[1:5]);kind=sys.argv[5];x=run(seed,fit,cal,held,kind);(P/f'result_{seed}.json').write_text(json.dumps(x,indent=2)+'\n');print('done',seed,x['status'],flush=True)
