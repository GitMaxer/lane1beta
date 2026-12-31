import json,time,statistics,sys,hashlib
from pathlib import Path
import numpy as np
from bitmap_sbc import BitmapSBC
from tools.probes.deep_research.historical_exact_dht import HistoricalExactDHT,HistoricalRow
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus

def run(seed,n,mode):
 rng=np.random.default_rng(seed);H=SBCVSAShardedHippocampus(shard_capacity=n,seed=seed);s,b,w=4,16,64
 inactive=(round(.5*(w-1))+3*np.arange(b))%w
 a=rng.integers(0,w,size=(n+16,s,b));a[:,1,:]=np.where(rng.random((n+16,b))<.2,a[:,1,:],inactive)
 if mode=='clustered':
  base=rng.integers(0,w,size=(16,s,b));base[:,1,:]=np.where(rng.random((16,b))<.4,base[:,1,:],inactive)
  for i in range(len(a)):a[i]=np.where(rng.random((s,b))<.8,base[i%16],a[i])
 # Actual native insert, eviction, and live pre-bind source codes.
 t=time.perf_counter()
 for i,v in enumerate(a):H.store_composite_episode([tuple(map(int,c))for c in v],float(rng.uniform(0,1.)))
 store=time.perf_counter()-t
 ids=tuple(sorted(H.episodes_vsa));assert ids==tuple(range(16,n+16));assert set(H.episode_slot_codes)==set(ids)
 rows=tuple(HistoricalRow(eid,H.episode_slot_codes[eid],H.episodes_vsa[eid][1])for eid in ids)
 t=time.perf_counter();h=HistoricalExactDHT(rows,source_receipt_sha256=hashlib.sha256(repr(rows).encode()).hexdigest(),shards=s,blocks=b,block_len=w);packed_build=time.perf_counter()-t
 t=time.perf_counter();ix=BitmapSBC(h);index_build=time.perf_counter()-t
 results=[]
 for j,noise in enumerate([0,2,5,8]*4):
  eid=int(rng.choice(ids));v=a[eid].copy()
  for k in range(s):
   p=rng.choice(b,noise,replace=False);v[k,p]=(v[k,p]+rng.integers(1,w,noise))%w
  q=tuple(tuple(map(int,c))for c in v)
  t=time.perf_counter();truth=h._score(q,5);scan=time.perf_counter()-t
  t=time.perf_counter();pure,work,_=ix.query(q,5,False);bitmap=time.perf_counter()-t
  t=time.perf_counter();adaptive,work2,fallback=ix.query(q,5,True);adapt=time.perf_counter()-t
  assert pure==adaptive==truth and work==work2
  t=time.perf_counter();lsh=H.retrieve_multiprobe(list(q),ca1_mismatch=.8,top_k=5);lsh_time=time.perf_counter()-t
  oracle=[z[0]for z in truth];ls=lsh['top_episode_ids']
  results.append(dict(noise=noise,oracle_top1=oracle[0]==eid if oracle else False,lsh_top1=ls[0]==eid if ls else False,oracle_top5=eid in oracle,lsh_top5=eid in ls,overlap=len(set(ls)&set(oracle)),oracle_size=len(oracle),candidate_shard_rows=work,scan_s=scan,bitmap_s=bitmap,adaptive_s=adapt,lsh_s=lsh_time,fallback=fallback,lsh_inspected=lsh['inspected_records']))
 return dict(seed=seed,n=n,mode=mode,tests=results,packed_estimated_bytes=h.index_estimate_bytes,bitmap_int_bytes=ix.index_bytes,store_s=store,index_build_s=index_build,packed_build_s=packed_build)

if __name__=='__main__':
 path=Path(sys.argv[1]);allrows=[]
 for seed in(8911,8913,8917,8919):
  for n in(256,2048,9600):
   for mode in('iid','clustered'):
    r=run(seed,n,mode);allrows.append(r);print(seed,n,mode,'rows',len(r['tests']),'adaptive',round(sum(t['adaptive_s']for t in r['tests']),4),'scan',round(sum(t['scan_s']for t in r['tests']),4),flush=True)
    path.write_text(json.dumps(dict(status='in_progress',rows=allrows),indent=2)+'\n')
 path.write_text(json.dumps(dict(status='complete',rows=allrows),indent=2)+'\n')
