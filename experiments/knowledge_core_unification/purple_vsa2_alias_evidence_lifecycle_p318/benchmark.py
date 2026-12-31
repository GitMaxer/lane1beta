import argparse,json,random,time
from pathlib import Path
from .memory import Evidence,Memory,digest
def reference_resolve(index,key):
 v={r.canonical for r in index.get(key,{}).values()if r.status=='observed'}
 return ('observed',next(iter(v)))if len(v)==1 else ('conflict',None)if v else ('unknown',None)
def strong_revise(index,e):
 # Conventional persistent copy-on-write Python dict baseline, per-key copy.
 out=index.copy();bucket=out.get(e.key,{}).copy();bucket[e.group]=e;out[e.key]=bucket;return out
def run(n,updates,queries):
 rng=random.Random(318);base=[]
 for i in range(n):
  base.append(Evidence('scope-'+str(i%17),'role-'+str(i%4),'alias-'+str(i),'primary',0,'observed','canonical-'+str(i%19),digest(['observed',i])))
 start=time.perf_counter();m=Memory.initial();m=m.revise(tuple(base),expected=m.sha);build=time.perf_counter()-start
 start=time.perf_counter();index={}
 for e in base:index.setdefault(e.key,{})[e.group]=e
 build_ref=time.perf_counter()-start
 latest={e.key:e for e in base};events=[]
 for j in range(updates):
  e=rng.choice(base);old=latest[e.key];status=('observed','hypothesis','revoked')[j%3];can=None if status=='revoked' else 'canonical-'+str((j+7)%19);new=Evidence(*old.key,old.group,old.revision+1,status,can,digest(['revised',j]));latest[old.key]=new;events.append(new)
 old=m;start=time.perf_counter()
 for e in events:m=m.revise((e,),expected=m.sha)
 revise=time.perf_counter()-start
 start=time.perf_counter()
 for e in events:index=strong_revise(index,e)
 revise_ref=time.perf_counter()-start
 keys=[rng.choice(base).key for _ in range(queries)]+[('unknown','role-0','alias-unknown')]
 start=time.perf_counter();a=[m.resolve(k,expected=m.sha)for k in keys];query=time.perf_counter()-start
 start=time.perf_counter();b=[reference_resolve(index,k)for k in keys];query_ref=time.perf_counter()-start
 assert a==b
 assert old.resolve(base[0].key,expected=m.sha)==('stale',None)
 # Independent second source support and retraction, no overwriting other group.
 e=base[0];c=Evidence(*e.key,'secondary',0,'observed','independent-conflict',digest(['support',0]));current=m.resolve(e.key,expected=m.sha);n1=m.revise((c,),expected=m.sha);n2=n1.revise((Evidence(*c.key,c.group,1,'revoked',None,digest(['revoke',0])),),expected=n1.sha);assert n2.resolve(e.key,expected=n2.sha)==current and n2.sha!=m.sha
 return dict(n=n,updates=updates,queries=len(keys),exact=len(keys),build_seconds=build,dict_build_seconds=build_ref,update_seconds=revise,dict_update_seconds=revise_ref,query_seconds=query,dict_query_seconds=query_ref,total_seconds=build+revise+query,dict_total_seconds=build_ref+revise_ref+query_ref,final_pin=m.sha)
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[run(n,400,20000)for n in (1024,4096,16384)];a.out.write_text(json.dumps(rows,indent=2,sort_keys=True)+'\n');print(rows)
if __name__=='__main__':main()
