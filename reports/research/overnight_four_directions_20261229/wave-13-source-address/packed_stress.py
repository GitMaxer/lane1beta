"""Synthetic entropy stress of exact source-code search on measured anchor codes.
Adds no native owner and measures no semantic accuracy.
"""
import json,argparse,random,time,statistics
from pathlib import Path
import torch
from packed import *
from packed_probe import scale

def bench(panel,n,kind,parts,radius):
    rng=random.Random(171);codes=dict(panel['codes']);original=list(codes.values())
    for i in range(len(codes),n):
        if kind=='uniform':code=rng.getrandbits(128)
        else:
            code=rng.choice(original)
            for bit in rng.sample(range(128),rng.randint(5,20)):code^=1<<bit
        codes[i]=code
    t=time.perf_counter();index=MIH(codes,parts);build=(time.perf_counter()-t)*1e3
    qs=[r['q'] for r in panel['queries']][:12]
    tf=[];ti=[];counts=[];hits=[]
    for _ in range(3):
        t=time.perf_counter();x=[flat_knn(codes,q) for q in qs];tf.append((time.perf_counter()-t)*1e3)
        t=time.perf_counter();y=[index.radius(q,radius) for q in qs];ti.append((time.perf_counter()-t)*1e3)
        assert all(b['ranked']==[r for r in a if r[0]<=radius] for a,b in zip(x,y))
        counts.extend(v['n_candidates'] for v in y);hits.extend(v['inspections'] for v in y)
    return dict(n=n,kind=kind,parts=parts,query_count=len(qs),flat_ms=statistics.median(tf),index_ms=statistics.median(ti),
                build_ms=build,mean_candidates=sum(counts)/len(counts),mean_bucket_entries=sum(hits)/len(hits),probes=y[0]['probe_count'],postings=n*parts)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);panel=scale(a.dir/'address_scale_153.json');r=22
    out=[bench(panel,n,kind,parts,r) for n in (1000,10000,50000) for kind in ('uniform','clustered') for parts in (8,16)]
    (a.dir/'packed_stress.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
