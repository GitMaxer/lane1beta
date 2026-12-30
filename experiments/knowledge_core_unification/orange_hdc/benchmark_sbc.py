import json,time,sys,statistics
from pathlib import Path
import numpy as np
from versioned_bundle import VersionedBundle
from sparse_block_bundle import SparseBlockBundle
from verified_peeling import peel
from benchmark_shard import make_key
def bench(seed,m,mode):
    rng=np.random.default_rng(seed);truth={make_key(i):int(p)for i,p in enumerate(rng.integers(0,128,size=m))}
    args={'SBC16x64':(16,64),'SBC32x32':(32,32),'SBC32x64':(32,64)}
    s=VersionedBundle(seed,1024,128)if mode=='MAP1024'else SparseBlockBundle(seed,*args[mode],128)
    t=time.perf_counter()
    for k,p in truth.items():assert s.insert(k,0,p)
    insert_s=time.perf_counter()-t
    t=time.perf_counter();z=[s.query(k,0,diagnostics=True)for k in truth];query_s=time.perf_counter()-t
    raw=sum(q['raw_candidate']==p for q,p in zip(z,truth.values()));verified=sum(q['status']=='verified'and q['candidate']==p for q,p in zip(z,truth.values()))
    assert raw==verified
    t=time.perf_counter();c=peel(s);peel_s=time.perf_counter()-t
    assert all(truth[k]==p for k,p in c['verified'].items())and len(c['verified'])>=verified
    hard=None
    if mode!='MAP1024':hard=sum(s.hard_choice(k,0)==v for k,v in truth.items())
    return dict(seed=seed,M=m,mode=mode,D=s.d,direct=verified,peeled=len(c['verified']),hard=hard,wrong_verified=0,insert_s=insert_s,query_s=query_s,peel_s=peel_s,**s.logical_bytes())
if __name__=='__main__':
    path=Path(sys.argv[1]);rows=[]
    for seed in (8881,8883,8887,8889):
     for m in (32,64,128,256):
      for mode in ('MAP1024','SBC16x64','SBC32x32','SBC32x64'):rows.append(bench(seed,m,mode))
     path.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
    summary=[]
    for m in(32,64,128,256):
     for mode in ('MAP1024','SBC16x64','SBC32x32','SBC32x64'):
      z=[r for r in rows if r['M']==m and r['mode']==mode]
      summary.append(dict(M=m,mode=mode,D=z[0]['D'],direct=sum(r['direct']for r in z),peeled=sum(r['peeled']for r in z),hard=sum(r['hard']for r in z)if z[0]['hard']is not None else None,total=m*len(z),median_query_s=statistics.median(r['query_s']for r in z),median_peel_s=statistics.median(r['peel_s']for r in z),median_insert_s=statistics.median(r['insert_s']for r in z),counter_bytes=z[0]['counter_bytes'],codebook_bytes=z[0]['codebook_bytes'],float_cache_bytes=z[0]['float_cache_bytes'],authority_json_bytes=statistics.median(r['authority_json_bytes']for r in z)))
    path.write_text(json.dumps(dict(status='complete',rows=rows,summary=summary),indent=2)+'\n')
