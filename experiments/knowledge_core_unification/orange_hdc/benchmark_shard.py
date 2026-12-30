import json,time,sys,statistics
from pathlib import Path
import numpy as np
from versioned_bundle import VersionedBundle,Key
def make_key(i):return Key('id'+str(i//16),'role'+str((i//4)%4),'ctx'+str(i%4),'rel','source'+str(i))
def run(seed,m,mode):
    rng=np.random.default_rng(seed);v=128;truth={make_key(i):int(p)for i,p in enumerate(rng.integers(0,v,size=m))}
    args={'single':(8192,1,'hash',None,False),'hash':(1024,8,'hash',None,False),'balanced_cap':(1024,8,'balanced',64,False),'grow_cap':(1024,8,'balanced',64,True)}[mode]
    d,n,route,cap,grow=args;b=VersionedBundle(seed,d,v,n,route,cap,grow)
    t=time.perf_counter();accepted=[k for k,p in truth.items()if b.insert(k,0,p)];insert_s=time.perf_counter()-t
    t=time.perf_counter();rows=[b.query(k,0,diagnostics=True)for k in accepted];query_s=time.perf_counter()-t
    raw=sum(z['raw_candidate']==truth[k]for k,z in zip(accepted,rows));verified=sum(z['status']=='verified'and z['candidate']==truth[k]for k,z in zip(accepted,rows));wrong=sum(z['status']=='verified'and z['candidate']!=truth[k]for k,z in zip(accepted,rows))
    assert verified==raw and wrong==0
    t=time.perf_counter();q=[truth[k]for k in accepted];exact_s=time.perf_counter()-t
    return dict(seed=seed,M=m,mode=mode,accepted=len(accepted),capacity_refused=m-len(accepted),raw_correct=raw,verified=verified,candidate_refused=len(accepted)-verified,wrong_verified=wrong,loads=b.loads,**b.logical_bytes(),insert_s=insert_s,query_s=query_s,exact_lookup_s=exact_s)
if __name__=='__main__':
    path=Path(sys.argv[1]);rows=[]
    for seed in (8819,8821,8823,8827):
     for m in (256,512,768):
      for mode in ('single','hash','balanced_cap','grow_cap'):rows.append(run(seed,m,mode))
     path.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
    summary=[]
    for m in (256,512,768):
     for mode in ('single','hash','balanced_cap','grow_cap'):
      z=[q for q in rows if q['M']==m and q['mode']==mode]
      summary.append(dict(M=m,mode=mode,accepted=sum(q['accepted']for q in z),verified=sum(q['verified']for q in z),raw_correct=sum(q['raw_correct']for q in z),total=m*len(z),wrong_verified=sum(q['wrong_verified']for q in z),capacity_refused=sum(q['capacity_refused']for q in z),median_counter_bytes=statistics.median(q['counter_bytes']for q in z),median_codebook_bytes=statistics.median(q['codebook_bytes']for q in z),median_float_cache_bytes=statistics.median(q['float_cache_bytes']for q in z),median_authority_bytes=statistics.median(q['authority_json_bytes']for q in z),median_query_s=statistics.median(q['query_s']for q in z),median_exact_lookup_s=statistics.median(q['exact_lookup_s']for q in z)))
    path.write_text(json.dumps(dict(status='complete',rows=rows,summary=summary),indent=2)+'\n')
