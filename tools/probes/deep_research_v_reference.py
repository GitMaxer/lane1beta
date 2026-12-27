#!/usr/bin/env python3
"""Reproduce the three Deep Research V hypotheses using NumPy reference kernels.

The different RNG (NumPy PCG64) is an independent replication rather than an
exact replay of the report's JS LCG. Output is never native release evidence.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.probes.deep_research.memory import provenance_fusion, constrained_ca3_delta, bounded_ca3_delta
from tools.probes.deep_research.frontier import candidate_frontier


def run(seeds=(42,43,44,45,46),samples=2000,vocab=2048,queries=16):
    rows=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        # Shared Gaussian A-noise vs independent B. Oracle covariance;
        # use the reference fusion only to calculate fixed weights.
        for n in (1,2,4,8):
            cov=np.zeros((n+1,n+1));cov[:n,:n]=1
            cov[:n,:n]+=.04*np.eye(n);cov[-1,-1]=.64
            calibrated=provenance_fusion(np.ones((n+1,1)),cov,[('a',)]*n+[('b',)],shrinkage=0)
            for shift in (False,True):
                y=rng.choice([-1.,1.],samples)
                shared=rng.normal(size=samples)
                if shift: shared+=-2*y*(rng.random(samples)<.25)
                a=y[:,None]+shared[:,None]+.2*rng.normal(size=(samples,n))
                b=y+.8*rng.normal(size=samples)
                x=np.column_stack((a,b))
                independent=1/np.diag(cov);independent/=independent.sum()
                weights={'equal':np.ones(n+1)/(n+1),'independent':independent,
                         'provenance':calibrated['weights']}
                for model,w in weights.items():
                    z=x@w
                    rows.append({'experiment':'A','seed':seed,'copies':n,'shift':shift,'method':model,
                                 'n':samples,'accuracy':float(np.mean(np.sign(z)==y)),'mse':float(np.mean((z-y)**2))})
        for flip in (.5,.15,.05,.01):
            d,n=64,32
            p=rng.choice([-1.,1.],d)
            keys=p[None,:]*np.where(rng.random((n,d))<flip,-1.,1.)
            vals=rng.choice([-1.,1.],(n,d));v=rng.choice([-1.,1.],d)
            W=vals.T@keys/d;np.fill_diagonal(W,0)
            R=constrained_ca3_delta(W,keys[0],v,keys[1:])
            soft=bounded_ca3_delta(W,keys[0],v,keys[1:])
            plain=np.outer(v-W@keys[0],keys[0])/(d-1)
            np.fill_diagonal(plain,0)
            for name,c in [('delta',np.clip(W+plain,-1,1)),('projection_clipped',np.clip(R['candidate'],-1,1)),
                           ('projection_unbounded',R['candidate']),('bounded_ls',soft['candidate'])]:
                rows.append({'experiment':'B','seed':seed,'flip':flip,'method':name,
                             'edit_rmse':float(np.sqrt(np.mean((c@keys[0]-v)**2))),
                             'spill_rmse':float(np.sqrt(np.mean(((c-W)@keys[1:].T)**2))),
                             'update_norm':float(np.linalg.norm(c-W)),
                             'projection_admitted':R['admitted_in_reference'],'projection_reasons':R['reasons']})
        w=rng.normal(size=(vocab,128))/np.sqrt(128)
        for q in range(queries):
            h=rng.normal(size=128)*(rng.random(128)<.1)
            if not np.any(h): h[0]=1.
            h/=np.linalg.norm(h)
            for bits in (8,6,4):
                result=candidate_frontier(w,h,bits=bits)
                rows.append({'experiment':'I','seed':seed,'query':q,'bits':bits,
                             'candidate_count':result['candidate_count'],'oracle_match':result['oracle_match'],
                             'approx_match':result['approximate_winner']==result['oracle_index']})
    return {'schema':'ziwago.deep_research_v.reference.v1','rng':'numpy_default_rng_pcg64',
            'seeds':list(seeds),'rows':rows,'execution_permitted':False,'release_permitted':False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=int,default=2000)
    p.add_argument('--vocab',type=int,default=2048)
    p.add_argument('--queries',type=int,default=16)
    a=p.parse_args()
    if min(a.samples,a.vocab,a.queries)<1 or a.vocab>50_257: p.error('invalid bounded reference size')
    result=run(samples=a.samples,vocab=a.vocab,queries=a.queries)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(f"rows={len(result['rows'])} release_permitted=false")
    return 0

if __name__=='__main__': raise SystemExit(main())
