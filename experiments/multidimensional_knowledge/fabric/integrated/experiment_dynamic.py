import json,time,resource
import numpy as np
from dynamic_fabric import *
from online_algebra import batch
SEEDS=(13101,13103);NS=('A','B');REL=('color','shape')
def run(seed):
 r=np.random.default_rng(seed);f=Fabric();data={};laws={};t=time.perf_counter()
 for ns in NS:
  f.init_scope(ns)
  for rel in REL:
   f.init_head(ns,rel);w=r.integers(0,5,(A,17));perm=r.permutation(5);laws[ns,rel]=(w,perm)
  data[ns]=[tuple(map(int,z))for z in r.integers(0,16,(3000,A))]
 def actual(ns,rel,x):
  w,p=laws[ns,rel];return int(p[sum(w[a,v]for a,v in enumerate(x))%5])
 for ns in NS:
  for i,x in enumerate(data[ns]):
   axes=tuple(enumerate(x));facts=tuple((rel,actual(ns,rel,x))for rel in REL)if i<384 else ()
   f.apply(Event(ns,f"e{i}",f"s{i}",-1,"append",axes,facts))
 build=time.perf_counter()-t;t=time.perf_counter()
 for ns in NS:
  for rel in REL:
   for i in range(384):f.enroll(ns,rel,f"s{i}","fit"if i<256 else "qual")
   assert f.requalify(ns,rel)
 fit=time.perf_counter()-t
 def verify(ns,rel,ids):
  h=f.heads[ns,rel];q=[f.query(ns,subject,rel)for subject in ids];x=[f.store.latest[ns,subject].axes for subject in ids]
  actuals=[actual(ns,rel,z)for z in x]
  assert all(a.kind=="conditional_known_schema"and a.value==b for a,b in zip(q,actuals))
  vx=[];vy=[]
  for subj in sorted(h.qual):
   info=f._info(h,f._snapshot(h,subj))
   if info is not None:vx.append(info[0]);vy.append(info[1])
  expected,rank,nh=batch(h.basis.schema,h.basis.active(),vx,vy,x)
  assert np.array_equal(expected,actuals)
  return len(q)
 old=[f"s{i}"for i in range(384,896)]
 checks=sum(verify(ns,rel,old)for ns in NS for rel in REL)
 # One endpoint correction affects only one scope head, other unaffected.
 oldv={k:h.version for k,h in f.heads.items()};h=f.heads['A','color'];orig=f.store.latest['A','s0'];v=dict(orig.facts)['color']
 t=time.perf_counter();f.apply(Event('A','contrary','s0',0,'correct',(),(('color',(v+1)%5),)))
 assert h.dirty and f.query('A','s384','color').kind=='unknown'
 assert f.query('A','s384','shape').kind=='conditional_known_schema'and f.query('B','s384','color').kind=='conditional_known_schema'
 assert not f.requalify('A','color')
 f.apply(Event('A','restore','s0',1,'correct',(),(('color',v),)))
 assert f.requalify('A','color');local=time.perf_counter()-t
 assert f.store.history['A','s0',0]==orig
 assert all(f.heads[k].version==oldv[k]for k in oldv if k!=('A','color'))
 checks+=verify('A','color',old)
 # Scope A alone expands a coordinate. Before observed source evidence, new
 # coordinates are valid observed input but undefined for qualified laws.
 old_atom=f.store.schemas['A'].ids.copy();assert f.add_atom('A',3)==16
 assert all(f.store.schemas['A'].ids[k]==v for k,v in old_atom.items())
 assert f.store.schemas['B'].counts[3]==16 and f.query('B','s384','shape').kind=='conditional_known_schema'
 for rel in REL:assert f.requalify('A',rel)
 x=r.integers(0,16,(352,A));x[:,3]=16;new=[tuple(map(int,z))for z in x]
 for i in range(256):f.apply(Event('A',f"newq{i}",f"q{i}",-1,'append',tuple(enumerate(new[i])),()))
 for rel in REL:assert all(f.query('A',f"q{i}",rel).kind=='unknown'for i in range(256))
 t=time.perf_counter()
 for i in range(256,352):
  x=new[i];facts=tuple((rel,actual('A',rel,x))for rel in REL)
  f.apply(Event('A',f"news{i}",f"ns{i}",-1,'append',tuple(enumerate(x)),facts))
  for rel in REL:f.enroll('A',rel,f"ns{i}",'fit'if i<288 else 'qual')
 for rel in REL:assert f.requalify('A',rel)
 update=time.perf_counter()-t
 for rel in REL:checks+=verify('A',rel,[f"q{i}"for i in range(256)])+verify('A',rel,old)
 # Actual coordinate correction/retraction must invalidate both dependent heads.
 old=f.store.latest['A','s2'];f.apply(Event('A','coordinate','s2',old.rev,'correct',((0,(old.axes[0]+1)%16),),()))
 assert all(f.heads['A',rel].dirty for rel in REL)
 assert all(f.query('A','s384',rel).kind=='unknown'for rel in REL)
 f.apply(Event('A','coordinate_restore','s2',old.rev+1,'correct',((0,old.axes[0]),),()))
 for rel in REL:assert f.requalify('A',rel)
 f.apply(Event('A','retract','s3',0,'retract'))
 assert all(f.heads['A',rel].dirty for rel in REL)
 for rel in REL:assert f.requalify('A',rel);checks+=verify('A',rel,[f"q{i}"for i in range(256)])
 assert f.query('B','s384','color').kind=='conditional_known_schema'
 # Observed-index exact, scoped new atom and explicit absence distinct.
 assert len(f.store.exact_lookup('A',((3,16),)))==352
 f.apply(Event('A','absent','q0',0,'correct',((3,ABSENT),),()))
 assert f.query('A','q0','color',closed_schema=True).kind=='unknown'
 assert 'q0' in f.store.exact_lookup('A',((3,ABSENT),))
 assert len(f.store.exact_lookup('A',((3,16),)))==351
 return dict(seed=seed,records=len(f.store.latest),events=len(f.store.events),checked_exact=checks,phase_s=[build,fit,local,update],
  head_versions={f'{a}|{b}':h.version for(a,b),h in f.heads.items()},admitted_new=512,scope_atoms={ns:len(s.ids)for ns,s in f.store.schemas.items()},
  model_bytes=sum(h.compiled.bytes for h in f.heads.values()),basis_bytes=sum(h.basis.basis_bytes for h in f.heads.values()),peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 for seed in SEEDS:print(json.dumps(run(seed),separators=(',',':'),sort_keys=True),flush=True)
