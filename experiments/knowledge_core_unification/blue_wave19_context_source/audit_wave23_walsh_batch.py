"""Actual row benchmark, separable Walsh versus dense wedge timing,
exact scalar/batched and cached/direct parity, no new physical ticks."""
import argparse,json,time,itertools
from pathlib import Path
from dataclasses import replace
from statistics import median
import numpy as np
from .wave23_actual_path_geometry import sha,require
from .wave23_walsh_path import parameters,carrier
from .wave23_walsh_batch import compile_bank,cached,direct,dense_batch

def measure(f,n=9):
    f();times=[]
    for _ in range(n):
        t=time.perf_counter();f();times.append(time.perf_counter()-t)
    return median(times)

def audit(d,seed=11981):
    B=d['repair_bank'];tab={int(k):np.asarray(v,float)for k,v in B['bank'].items()};classes={int(i):int(w['state'])if 'state'in w else int(np.argmax(w['posterior']))for i,w in B['witnesses'].items()if int(i)in tab}
    owner=d['frozen_pin'];pin=d['source']['source_pins'][0]
    rows=tuple((i,B['witnesses'][str(i)]['pole_sha'],tuple(v))for i,v in tab.items());P=parameters(seed);pairs=tuple((i,j)for i,j in itertools.permutations(sorted(tab),2)if classes[i]!=classes[j])
    p=compile_bank(rows,source_pin=pin,physical_owner=owner,seed=seed)
    x=np.stack([tab[i]for i,j in pairs]);y=np.stack([tab[j]for i,j in pairs]);w=direct(x,y,P[3][0]);c=cached(p,pairs,source_pin=pin,physical_owner=owner)
    s=np.stack([carrier(a,b,'walsh_wedge1',P,.22)for a,b in zip(x,y,strict=True)])
    delta=max(float(np.max(abs(w-c))),float(np.max(abs(w-s))));require(delta<1e-12,'cached/direct/scalar numerical parity')
    rev=cached(p,tuple((j,i)for i,j in pairs),source_pin=pin,physical_owner=owner)
    require(np.all(np.linalg.norm(c-rev,axis=1)>1e-8),'all physical reverse paths distinct')
    negatives=[]
    for bank,sp,op in ((p,'f'*64,owner),(p,pin,'f'*64),(replace(p,rows=p.rows[::-1]),pin,owner)):
        try:cached(bank,pairs,source_pin=sp,physical_owner=op);negatives.append(False)
        except ValueError:negatives.append(True)
    require(all(negatives),'stale and forged bank refusal')
    result=dict(owner=d['seed'],source_pin=pin,owner_pin=owner,rows=len(rows),pairs=len(pairs),scalar_cache_delta=delta,negative_refused=sum(negatives),timings=[])
    for n in (1,16,128,len(pairs)):
        if n>len(pairs):continue
        xa,ya=x[:n],y[:n];pp=pairs[:n]
        # Same normalized/tangent field; dense and Walsh are different
        # projections and may have different held accuracy. Cache/direct
        # are the same Walsh and must be equal above.
        t0=measure(lambda:dense_batch(xa,ya,P[0]));t1=measure(lambda:direct(xa,ya,P[3][0]));t2=measure(lambda:cached(p,pp,source_pin=pin,physical_owner=owner))
        result['timings'].append(dict(n=n,dense_s=t0,walsh_direct_s=t1,walsh_cached_s=t2,dense_to_direct=t0/t1,direct_to_cache=t1/t2))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--receipts',nargs='+',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    R=[audit(json.loads(f.read_text()))for f in a.receipts];a.out.write_text(json.dumps(R,indent=2,allow_nan=False))
