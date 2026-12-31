import argparse,json,random,time
from pathlib import Path
from hashlib import sha256
from .treap import Memory
from experiments.knowledge_core_unification.purple_vsa2_alias_evidence_lifecycle_p318.memory import Memory as Sharded,Evidence,Bucket,digest
def dict_lifecycle(base,events,keys):
 start=time.perf_counter();d={e.key:Bucket.build(e.key,[e])for e in base};order=sorted(d);pins={k:bytes.fromhex(digest([r.as_row for r in d[k].supports]))for k in order}
 def root(g):return sha256(str(g).encode()+b''.join(pins[k]for k in order)).hexdigest()
 p=root(1);build=time.perf_counter()-start;start=time.perf_counter()
 for i,e in enumerate(events,2):
  d=d.copy();prev=d[e.key];d[e.key]=Bucket.build(e.key,[e]);pins=pins.copy();pins[e.key]=bytes.fromhex(digest([e.as_row]));p=root(i)
 update=time.perf_counter()-start
 start=time.perf_counter();expected=p;out=[]
 for k in keys:
  assert p==expected;b=d.get(k);out.append(('unknown',None)if b is None else (b.status,b.canonical))
 query=time.perf_counter()-start
 return out,dict(build=build,update=update,query=query,total=build+update+query)
def run(n,updates,queries):
 rng=random.Random(322);base=[Evidence('scope-'+str(i%17),'role-'+str(i%4),'alias-'+str(i),'primary',0,'observed','canonical-'+str(i%19),digest(['observed',i]))for i in range(n)];keys=[rng.choice(base).key for _ in range(queries)]+[('unknown','role-0','alias-unknown')]
 latest={e.key:e for e in base};events=[]
 for j in range(updates):
  e=rng.choice(base);old=latest[e.key];status=('observed','hypothesis','revoked')[j%3];can=None if status=='revoked' else 'canonical-'+str((j+7)%19);new=Evidence(*old.key,old.group,old.revision+1,status,can,digest(['revised',j]));latest[old.key]=new;events.append(new)
 results={}
 ref,results['dict_integrity']=dict_lifecycle(base,events,keys)
 for name,klass in [('sharded',Sharded),('merkle_treap',Memory)]:
  start=time.perf_counter();m=klass.initial();m=m.revise(base,expected=m.sha);build=time.perf_counter()-start
  start=time.perf_counter()
  for e in events:m=m.revise((e,),expected=m.sha)
  update=time.perf_counter()-start
  start=time.perf_counter();out=[m.resolve(k,expected=m.sha)for k in keys];query=time.perf_counter()-start;assert out==ref
  results[name]=dict(build=build,update=update,query=query,total=build+update+query,exact=len(keys),pin=m.sha)
 return dict(n=n,updates=updates,queries=len(keys),results=results)
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[run(n,200,20000)for n in (4096,16384,65536)];a.out.write_text(json.dumps(rows,indent=2,sort_keys=True)+'\n');print(rows)
if __name__=='__main__':main()
