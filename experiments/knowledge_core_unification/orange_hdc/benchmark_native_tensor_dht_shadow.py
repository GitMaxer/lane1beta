import time,sys,json
from pathlib import Path
import numpy as np
from native_tensor_dht_shadow import TensorDHTShadow
from native_dht_window import NativeDHTWindow
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus

def run(seed,n,mode):
 r=np.random.default_rng(seed);H=SBCVSAShardedHippocampus(shard_capacity=n,seed=seed);a=r.integers(0,64,(n+16,4,16));inactive=(32+3*np.arange(16))%64;a[:,1,:]=np.where(r.random((n+16,16))<.2,a[:,1,:],inactive)
 if mode=='clustered':
  base=r.integers(0,64,(16,4,16));base[:,1,:]=np.where(r.random((16,16))<.4,base[:,1,:],inactive)
  for i in range(len(a)):a[i]=np.where(r.random((4,16))<.8,base[i%16],a[i])
 for x in a:H.store_composite_episode([tuple(map(int,c))for c in x],float(r.uniform(0.,1.)))
 assert tuple(sorted(H.episodes_vsa))==tuple(range(16,n+16));qs=[];ids=[]
 for j in range(16):
  i=int(r.integers(16,n+16));x=a[i].copy();noise=(0,2,5,8)[j%4]
  for k in range(4):
   p=r.choice(16,noise,replace=False);x[k,p]=(x[k,p]+r.integers(1,64,noise))%64
  qs.append(tuple(tuple(map(int,c))for c in x));ids.append(i)
 qs=tuple(qs);t=time.perf_counter();exact=NativeDHTWindow(H,validator='vectorized');open_s=time.perf_counter()-t;t=time.perf_counter();baseline=exact.query(H,qs);base_s=time.perf_counter()-t;rows=[];t=time.perf_counter()
 stock=[tuple(H.retrieve_multiprobe(list(q),top_k=5)['top_episode_ids'])for q in qs];stock_s=time.perf_counter()-t
 for d in(32,64):
  t=time.perf_counter();s=TensorDHTShadow(H,seed,d);sopen=time.perf_counter()-t
  try:
   whole=s.query(H,(qs[0],),limit=n);assert whole[0][1]==baseline.rows[0]
   for limit in(32,64):
    t=time.perf_counter();ans=s.query(H,qs,limit);dt=time.perf_counter()-t;ev=[]
    for j,(cand,rerank)in enumerate(ans):
     ex=tuple(x[0]for x in baseline.rows[j]);ret=tuple(x[0]for x in rerank);ev.append(dict(noise=(0,2,5,8)[j%4],native_origin_hit=ids[j]in stock[j],exact_origin_hit=ids[j]in ex,candidate_origin_hit=ids[j]in cand,rerank_origin_hit=ids[j]in ret,top5_overlap=len(set(ex)&set(ret)),candidate_exact_covered=len(set(ex)&set(cand)),exact_count=len(ex)))
    rows.append(dict(d=d,limit=limit,open_s=sopen,query_s=dt,bytes=s.bytes,events=ev))
  finally:s.close()
 stale=TensorDHTShadow(H,seed,32);H.store_composite_episode(list(qs[0]),.25)
 try:stale.query(H,(qs[0],));raise AssertionError('stale accepted')
 except ValueError:pass
 finally:stale.close();exact.close()
 return dict(seed=seed,n=n,mode=mode,exact_open_s=open_s,exact_query_s=base_s,stock_query_s=stock_s,stale_refused=True,rows=rows)
if __name__=='__main__':
 out=Path(sys.argv[1]);res=[]
 for seed in(9241,9243,9247,9249):
  for n in(256,1024,2048):
   for mode in('iid','clustered'):
    res.append(run(seed,n,mode));print(seed,n,mode,flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=res),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=res),indent=2)+'\n')
