"""Independent new source seeds. Compare exact lazy optimization and
matrix-free Walsh compression, with dense/ungated and uniform controls."""
import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from .geometry import Geometry,Reader,ARMS
from .fast import LazyReader,WalshGeometry
from .benchmark import make_core,corpus,evaluate
from ..blue_wave17_hypergraph.native_candidate import req

def run(core,seed,regime):
    rows,prov=corpus(core,seed,regime);labels=np.array([r['y']for r in rows])
    A=[i for i,r in enumerate(rows)if r['stage']=='A' and r['split']=='fit'];C=[i for i,r in enumerate(rows)if r['stage']=='A'and r['split']=='cal'];H=[i for i,r in enumerate(rows)if r['stage']=='A'and r['split']=='held']
    B=[i for i,r in enumerate(rows)if r['stage']=='B'and r['split']=='fit'];D=[i for i,r in enumerate(rows)if r['stage']=='B'and r['split']=='cal'];J=[i for i,r in enumerate(rows)if r['stage']=='B'and r['split']=='held']
    out={}
    for mode,gm in [('embedded',Geometry),('external',Geometry),('factorized_qr',Geometry),('factorized_walsh',WalshGeometry)]:
        m=mode if mode in ARMS else 'factorized';g=gm(seed+12150);f=[g.frame(r['roles'],m)for r in rows]
        arms={}
        for width in (256,512):
            ra=Reader.fit(g,m,width,[f[i]for i in A],labels[A],[f[i]for i in C],labels[C])
            rb=Reader.fit(g,m,width,[f[i]for i in A+B],labels[A+B],[f[i]for i in C+D],labels[C+D])
            fa=LazyReader(g,m,width,ra.weights,ra.gate);fb=LazyReader(g,m,width,rb.weights,rb.gate)
            result={}
            for k,pol in ((8,'adaptive'),(8,'uniform'),(3,'adaptive'),(3,'uniform'),(3,'permuted'),(1,'adaptive')):
                delta=0.;n=0
                for i in H+J:
                    for energy,ado in ((1.,0.),(.71,.2)):
                        x,j,a=rb.read(f[i],k,energy,ado,pol);y,l,b=fb.read(f[i],k,energy,ado,pol)
                        req(np.array_equal(j,l) and np.array_equal(a,b),'exact gates/cache routing')
                        delta=max(delta,float(np.max(abs(x-y))));n+=1
                req(delta==0.,'exact lazy resonance')
                old=evaluate(fa,[f[i]for i in H],labels[H],k,pol)
                later=evaluate(fb,[f[i]for i in H],labels[H],k,pol);new=evaluate(fb,[f[i]for i in J],labels[J],k,pol)
                # Same interleaved timing, exact same inputs, no precomputed
                # query output. Report medians of batch timings.
                t0=[];t1=[]
                for cycle in range(5):
                    for op in ((rb,fb)if cycle%2==0 else (fb,rb)):
                        t=time.perf_counter_ns()
                        for i in H+J:op.read(f[i],k,policy=pol)
                        (t0 if op is rb else t1).append((time.perf_counter_ns()-t)/(len(H)+len(J))/1000)
                result[f'{k}/{pol}']=dict(phaseA=old,afterB_old=later,afterB_new=new,retained=sum(x==y==t for x,y,t in zip(old['pred'],later['pred'],labels[H].tolist())),prior_correct=old['correct'],exact_rows=n,delta=delta,slow_us=statistics.median(t0),fast_us=statistics.median(t1))
            arms[str(width)]=result
        out[mode]=arms
    return dict(provenance=prov,arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[12061,12071,12073]);a=p.parse_args()
    res=[]
    for seed in a.seeds:
        c=make_core(seed,a.assets)
        try:
            for regime in ('additive','conditional'):
                res.append(run(c,seed,regime));a.out.write_text(json.dumps(res,allow_nan=False));print(seed,regime,flush=True)
        finally:c.close()
