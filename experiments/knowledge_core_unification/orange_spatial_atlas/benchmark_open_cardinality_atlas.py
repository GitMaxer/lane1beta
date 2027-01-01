"""A77: unknown-cardinality geometric cleanup and interference cancellation.
No source count, target label, score masking, or externally supplied stop
count in candidate selection. Evaluates observed OEWN edges, not truth.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
from .benchmark_typed_neighborhood_atlas import source,groups,unitphase,chart
from .benchmark_degree_allocated_atlas import selection
from .benchmark_energy_balanced_atlas import allocate,build
from .benchmark_hierarchical_atlas import PIN

LIMIT=16
def zscores(points,q):
    # Independent random unit phases: variance of Re(ip)=norm(q)^2/2.
    norm=np.linalg.norm(q)
    if norm<1e-10:return np.zeros(len(points),np.float32)
    return (np.real(points@np.conj(q))*(np.sqrt(2)/norm)).astype(np.float32)

def onepass(points,q,minz):
    sc=zscores(points,q);ix=np.argpartition(-sc,LIMIT-1)[:LIMIT];ix=ix[np.argsort(-sc[ix],kind='stable')]
    return [(int(a),float(sc[a]))for a in ix if sc[a]>=minz]

def peel(points,q,minz):
    # Nonnegative orthogonal matching pursuit. No source count or target.
    # Previous selections are excluded only to avoid duplicate output.
    chosen=[];trace=[];res=q.copy();target=np.r_[q.real,q.imag].astype(np.float64)
    for step in range(LIMIT):
        sc=zscores(points,res)
        sc[chosen]=-np.inf
        a=int(sc.argmax());z=float(sc[a])
        if z<minz:break
        chosen.append(a);trace.append((a,z))
        A=points[chosen].T
        X=np.concatenate((A.real,A.imag),axis=0).astype(np.float64)
        beta,_=nnls(X,target,maxiter=LIMIT*12)
        res=(q-A@beta).astype(np.complex64)
        if np.linalg.norm(res)<=1e-6*max(np.linalg.norm(q),1e-12):break
    return trace

def prefix(trace,threshold):
    # For sequential cleanup, stop at first uncertified residual step,
    # even if a later residual would have passed.
    out=[]
    for a,z in trace:
        if z<threshold:break
        out.append(a)
    return set(out)

POLICIES=[('dense',None),('equal_energy',(0.,0.,.5)),('sqrt_floor_energy',(.5,.5,.5))]
def traces(g,queries,points,roles,seed,cap,policy,noise,thresholds):
    rng=np.random.default_rng(seed);result=[];minz=min(thresholds)
    for h,r in queries:
        z=g[h]
        if policy is None:v,addr=chart(z,None,points,roles,'dense',cap)
        else:
            addr=allocate(z,cap,policy[0],policy[1]);v=build(z,cap,points,addr,policy[2])
        n=(rng.normal(size=cap)+1j*rng.normal(size=cap)).astype(np.complex64);n*=noise*np.linalg.norm(v)/max(np.linalg.norm(n),1e-12)
        i,j=addr[r];q=(v+n)[i:j]
        if policy is None:q=q*roles[r,:cap].conj()
        P=np.ascontiguousarray(points[:,i:j])
        # No known cardinality is passed to either decoder.
        t=onepass(P,q,minz);p=peel(P,q,minz)
        result.append((z[r],t,p))
    return result

def metrics(rows,method,threshold):
    tp=fp=fn=nonempty=wrong_query=exact=single=single_n=0
    for target,a,b in rows:
        pred=prefix(a if method=='onepass' else b,threshold)
        c=len(target&pred);e=len(pred-target);miss=len(target-pred)
        tp+=c;fp+=e;fn+=miss;nonempty+=bool(pred);wrong_query+=e>0;exact+=pred==target
        if len(target)==1:single_n+=1;single+=pred==target
    return dict(n=len(rows),tp=tp,fp=fp,fn=fn,nonempty=nonempty,wrong_query=wrong_query,exact=exact,single=single,single_n=single_n,
        precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1))
def run(seed,ids,rels,edges):
    g=groups(edges);C,H=selection(seed,g);rng=np.random.default_rng(seed+77)
    points=unitphase(rng,(len(ids),256));roles=unitphase(rng,(len(rels),256));out=[]
    bound=float(np.sqrt(2*np.log(len(ids)/.05)))
    thresholds=sorted(set([3.5,4.,4.5,5.,bound,5.75,6.,6.5,7.,100.]))
    for cap in (32,128,256):
        modes=[]
        for name,policy in POLICIES:
            cal=[traces(g,C,points,roles,seed+7,cap,policy,n,thresholds)for n in (0.,.35)]
            held=[traces(g,H,points,roles,seed+8,cap,policy,n,thresholds)for n in (0.,.35,.7)]
            for method in ('onepass','peel'):
                opts=[]
                for t in thresholds:
                    panels=[metrics(a,method,t)for a in cal];tp=sum(x['tp']for x in panels);fp=sum(x['fp']for x in panels)
                    # Conservative empirical CAL gate; empty output is
                    # allowed if none is safe. No guarantee on HELD.
                    ok=(fp==0 or tp/max(tp+fp,1)>=.99) and all(x['wrong_query']/x['n']<=.05 for x in panels)
                    opts.append(dict(threshold=t,cal=panels,ok=ok,utility=tp))
                sel=max((i for i in range(len(opts))if opts[i]['ok']),key=lambda i:(opts[i]['utility'],opts[i]['threshold']))
                t=opts[sel]['threshold']
                row=dict(policy=name,method=method,selected=t,cal=opts[sel]['cal'],held=[metrics(a,method,t)for a in held],
                         analytic_bound=bound,analytic_held=[metrics(a,method,bound)for a in held],cal_curve=opts)
                modes.append(row)
                print(seed,2*cap,name,method,'selected',t,'held',[(x['tp'],x['fp'],x['fn'],x['exact'])for x in row['held']],flush=True)
        out.append(dict(width=2*cap,modes=modes))
    return dict(seed=seed,cal=len(C),held=len(H),results=out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--xml',type=Path,required=True);a=p.parse_args()
    ids,rels,edges=source(a.xml);out=[]
    for seed in (13001,13002,13003):
        out.append(run(seed,ids,rels,edges))
        Path(__file__).with_name('A77_RESULTS.json').write_text(json.dumps(dict(scope='Fresh observed OEWN topology; unknown-cardinality one-pass threshold vs nonnegative residual cleanup, empirical CAL fidelity gate and ideal independent phase null bound; full pool, equal max 16 decisions, no source proof or target mask',archive=PIN,source='https://en-word.net/static/english-wordnet-2025.xml.gz',references=['https://arxiv.org/abs/1707.01429','https://arxiv.org/abs/2301.10352','https://pubmed.ncbi.nlm.nih.gov/37187162/'],rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
