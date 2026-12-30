import json,time,sys,statistics
from pathlib import Path
import numpy as np
from versioned_bundle import VersionedBundle,commitment,code
from verified_peeling import peel,exhaustive
from benchmark_shard import make_key
from joint_cleanup import decode

def bench(seed,d,m,noise):
    rng=np.random.default_rng(seed);truth={make_key(i):int(p)for i,p in enumerate(rng.integers(0,128,size=m))}
    s=VersionedBundle(seed,d,128)
    for k,p in truth.items():assert s.insert(k,0,p)
    if noise:s.bundles[0]+=rng.integers(-2,3,d,dtype=np.int32)
    key_order=list(truth);codes=np.stack([code(seed,k,d)for k in key_order]);v=np.array(list(truth.values()),dtype=np.int64)
    t=time.perf_counter();z=decode(codes,s.book,s.bundles[0]);joint_s=time.perf_counter()-t
    raw_direct=int((z['initial']==v).sum());raw_joint=int((z['decoded']==v).sum())
    direct_verified=sum(s.directory[k].commitment==commitment(k,0,int(z['initial'][i]))for i,k in enumerate(key_order))
    joint_verified=sum(s.directory[k].commitment==commitment(k,0,int(z['decoded'][i]))for i,k in enumerate(key_order))
    t=time.perf_counter();p=peel(s);peel_s=time.perf_counter()-t
    t=time.perf_counter();e=exhaustive(s);scan_s=time.perf_counter()-t
    assert e==truth
    assert all(truth[k]==q for k,q in p['verified'].items())and len(p['verified'])>=direct_verified
    assert direct_verified==raw_direct and joint_verified==raw_joint
    return dict(seed=seed,D=d,M=m,noise=noise,direct=direct_verified,joint=joint_verified,peeled=len(p['verified']),exact_scan=len(e),unresolved=len(p['unresolved']),reports=p['reports'],joint_s=joint_s,peel_s=peel_s,scan_s=scan_s)
if __name__=='__main__':
    path=Path(sys.argv[1]);rows=[]
    for s in (8861,8863,8867,8869):
     for d in (512,1024,2048):
      for m in (64,128,256,512):rows.append(bench(s,d,m,False))
     rows.append(bench(s,1024,256,True));path.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
    groups={}
    for q in rows:groups.setdefault((q['D'],q['M'],q['noise']),[]).append(q)
    summary=[dict(D=k[0],M=k[1],noise=k[2],direct=sum(z['direct']for z in rr),joint=sum(z['joint']for z in rr),peeled=sum(z['peeled']for z in rr),total=sum(z['M']for z in rr),fully_recovered=sum(z['peeled']==z['M']for z in rr),median_peel_s=statistics.median(z['peel_s']for z in rr),median_scan_s=statistics.median(z['scan_s']for z in rr))for k,rr in groups.items()]
    path.write_text(json.dumps(dict(status='complete',rows=rows,summary=summary),indent=2)+'\n')
