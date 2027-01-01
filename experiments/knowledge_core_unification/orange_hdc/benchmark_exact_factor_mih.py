import json,random,sys,time,tracemalloc
from pathlib import Path
from bounded_resonator import commitment
from exact_factor_mih import build,query,exhaustive
def run():
 rows=[]
 for seed in(18701,18703):
  rng=random.Random(seed)
  for d,n in ((512,16),(1024,32)):
   books=[[rng.getrandbits(d)for _ in range(n)]for _ in range(4)]
   for r in (0,8,32,64):
    domains=[tuple(range(n))]*4
    t=time.perf_counter();idx=build(d,books,domains,r);prep=time.perf_counter()-t
    for panel in range(4):
     ids=tuple(rng.randrange(n)for _ in range(4));q=0
     for b,i in zip(books,ids):q^=b[i]
     q^=sum(1<<j for j in rng.sample(range(d),r))
     t=time.perf_counter();ref=exhaustive(idx,q);dense=time.perf_counter()-t
     t=time.perf_counter();got=query(idx,q,commitment(ids));fast=time.perf_counter()-t
     assert got['matches']==ref and got['candidate']==ids
     rows.append(dict(seed=seed,d=d,n=n,r=r,panel=panel,prep_s=prep,dense_s=dense,mih_s=fast,entries=idx.entries,all_pairs=len(idx.left)*len(idx.right),comparisons=got['comparisons'],lookups=got['lookups'],exact=True))
 return dict(status='complete',rows=rows,synthetic_only=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(),indent=2)+'\n')
