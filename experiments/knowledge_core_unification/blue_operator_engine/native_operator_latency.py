"""Fit a deterministic CPU latency prior on independent timing seed 12161.

Seed 12163 is held diagnostic only. This never updates default native selector
cost, and does not claim joules, GPU transfer, or source-disjoint vocabulary.
"""
import argparse,json,lzma
from pathlib import Path
import numpy as np
from hashlib import sha256
PLANS=('original','tensor','phasor','hybrid')
COUNTERS=('phase_channels','hash_terms','products','fft_bins','fold_additions',
          'memory_macs','weight_muls','normalization_terms','reindex_terms',
          'source_sign_terms','pair_address_terms','diagnostic_count_terms',
          'support_scan_terms','complex_products','complex_additions')

def load(p):
    p=Path(p);b=p.read_bytes()
    return json.loads(lzma.decompress(b) if p.suffix=='.xz' else b)

def dataset(d):
    rows=[]
    for p in PLANS:
        for r in d['arms'][p]['records']:
            if not r['warmup']:
                rows.append(dict(plan=p,rep=r['rep'],i=r['i'],y=r['reader_ns']/1000.,
                                 counts=[r['cost'].get(k,0)for k in COUNTERS]))
    return rows

def positive_ridge_fit(X,y,regularization=1e-3):
    """Fixed robust nonnegative ridge, no external optimizer or held tuning."""
    X=np.asarray(X,float);y=np.asarray(y,float)
    scale=np.maximum(1.,np.max(X,axis=0));Z=X/scale
    w=np.zeros(X.shape[1]);w[0]=np.median(y)
    # Huber-style reweighting handles concurrent wall-time outliers. Fixed
    # number of iterations and threshold computed only on training residual.
    for _ in range(5):
        e=Z@w-y;mad=max(1.,1.4826*np.median(abs(e-np.median(e))))
        weights=np.minimum(1.,2.5*mad/np.maximum(abs(e),1e-12))
        gram=(Z*weights[:,None]).T@Z+regularization*np.eye(Z.shape[1])
        vec=Z.T@(weights*y)
        step=1/max(float(np.linalg.norm(gram,2)),1e-12)
        for _ in range(1500):
            w=np.maximum(0.,w-step*(gram@w-vec))
    return w/scale

def matrix(rows,plans=True):
    return np.asarray([[1.,*(float(r['plan']==p)for p in PLANS)] + r['counts'] if plans else [1.]+r['counts'] for r in rows],float)

def metrics(rows,pred):
    y=np.asarray([r['y']for r in rows]);p=np.asarray(pred)
    obs={q:float(np.median(y[[r['plan']==q for r in rows]])) for q in PLANS}
    est={q:float(np.median(p[[r['plan']==q for r in rows]])) for q in PLANS}
    order=lambda d:sorted(PLANS,key=d.get)
    ot,pt=order(obs),order(est);n=len(PLANS);rho=1-6*sum((ot.index(x)-pt.index(x))**2 for x in PLANS)/(n*(n*n-1))
    return dict(n=len(y),mean_abs_us=float(np.mean(abs(y-p))),median_abs_us=float(np.median(abs(y-p))),
                median_relative_abs=float(np.median(abs(y-p)/np.maximum(y,1e-12))),
                observed_plan_median_us=obs,predicted_plan_median_us=est,
                observed_rank=ot,predicted_rank=pt,spearman_plan_rank=rho)

def fit(train,held,pin):
    a=dataset(train);b=dataset(held)
    priors={p:float(np.median([r['y']for r in a if r['plan']==p]))for p in PLANS}
    fixed_prior={k:v/max(priors.values())for k,v in priors.items()}
    y=np.array([r['y']for r in a]);out={}
    # Predeclared plan median baseline; no held ranking changes prior.
    out['plan_median']=metrics(b,[priors[r['plan']]for r in b])
    for name,use_plan in (('primitive_only_nnls',False),('primitive_plus_plan_nnls',True)):
        X=matrix(a,use_plan);coef=positive_ridge_fit(X,y)
        out[name]=dict(weights=coef.tolist(),features=['intercept']+(['plan:'+p for p in PLANS]if use_plan else [])+list(COUNTERS),
                       fit=metrics(a,X@coef),held=metrics(b,matrix(b,use_plan)@coef))
    # Deterministic work proxy: median count per plan, rank only (not µs).
    counts={p:float(np.median([sum(r['counts'])for r in a if r['plan']==p]))for p in PLANS}
    obs=out['plan_median']['observed_plan_median_us']
    a_rank=sorted(PLANS,key=counts.get);b_rank=sorted(PLANS,key=obs.get);n=len(PLANS)
    return dict(schema='blue.cpu_latency_prior.v1',train_seed=train['seed'],held_seed=held['seed'],source_sha256=pin,
                prior_median_us=priors,normalized_costs=fixed_prior,declared_use='future CPU native arms only, no default change',
                empirical_count_proxy_median=counts,count_proxy_rank=a_rank,held_actual_rank=b_rank,
                count_proxy_spearman=1-6*sum((a_rank.index(x)-b_rank.index(x))**2 for x in PLANS)/(n*(n*n-1)),
                controls=out)

def read_cost_prior(path):
    d=load(path)
    if d.get('schema')!='blue.cpu_latency_prior.v1' or d.get('train_seed')!=12161 or d.get('held_seed')!=12163:
        raise ValueError('unknown calibration receipt')
    c=d['normalized_costs']
    if set(c)!=set(PLANS) or not all(np.isfinite(v) and v>0 for v in c.values()):raise ValueError('invalid plan costs')
    return c

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--speed',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    data={d['seed']:d for d in load(a.speed)}
    d=fit(data[12161],data[12163],sha256(a.speed.read_bytes()).hexdigest())
    a.out.write_text(json.dumps(d,allow_nan=False,indent=2))
    print(json.dumps({k:v for k,v in d.items()if k!='controls'},indent=2))
    print({k:(v.get('held',v)['median_abs_us'],v.get('held',v)['spearman_plan_rank'])for k,v in d['controls'].items()})
