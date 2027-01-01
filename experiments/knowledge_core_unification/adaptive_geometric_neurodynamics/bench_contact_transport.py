"""Synthetic, equal 64-contact transport qualification (not organism evidence)."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from .contact_transport import ContactProjector

N=7; C=8; D=64
ARMS=('gather','balanced','dense','flat')

def unit(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    return x/np.maximum(n,1e-12)

def fit(X,y):
    return np.array([unit(np.array([X[y[:,b]==c].mean(axis=0) for c in range(C)])) for b in range(N)])

def one(seed, density, budget):
    rng=np.random.default_rng(seed)
    m=rng.permutation(np.arange(D)%N)
    p=ContactProjector(np.arange(N)[:,None]==m,seed=seed)
    # Strong flat control: every logical feature has a distinct codebook;
    # readout may exploit all 64 physical contacts, not just its own branch.
    raw=rng.normal(size=(N,C,D)); support=np.zeros_like(raw,bool)
    for i in range(N):
        for c in range(C): support[i,c,rng.choice(D,density,replace=False)]=True
    code=unit(raw*support)
    y=rng.integers(0,C,size=(384,N)); train=y[:192]; test=y[192:]
    assert len(set(map(tuple,train)).intersection(map(tuple,test)))==0
    src=code[np.arange(N)[None,:],y]
    active=src!=0
    noisy=unit(src+active*rng.normal(scale=.25/np.sqrt(density),size=src.shape))
    assert noisy.shape==(384,N,D)
    rows=[]
    for mode in ARMS:
        t=time.perf_counter(); frames=[p.project(x,mode=mode,budget=budget) for x in noisy]; sec=time.perf_counter()-t
        X=np.array([f.values for f in frames]); trainX=X[:192]; testX=X[192:]
        prototypes=fit(trainX,train)
        global_pred=np.argmax(np.einsum('md,bcd->mbc',unit(testX),prototypes),axis=2)
        local_pred=[]
        for b,ids in enumerate(p.indices):
            Xb=X[:,ids]
            proto=unit(np.array([Xb[:192][train[:,b]==c].mean(axis=0) for c in range(C)]))
            local_pred.append(np.argmax(unit(Xb[192:])@proto.T,axis=1))
        local=np.array(local_pred).T
        recovery=[]
        if mode!='flat':
            for f,x in zip(frames[192:],noisy[192:]):
                inv=p.reconstruct(f)
                recovery.extend(np.sum(unit(inv)*x,axis=1).tolist())
        rows.append(dict(mode=mode,seed=seed,density=density,budget=budget,n=int(test.size),
            global_correct=int((global_pred==test).sum()),local_correct=int((local==test).sum()),
            full_combos_correct=int(np.all(global_pred==test,axis=1).sum()),
            absent_branches=sum(sum(c==0 for c in f.per_branch_count) for f in frames[192:]),
            contacts=float(np.mean([f.contact_count for f in frames])),avg_ops=float(np.mean([f.multiply_adds for f in frames])),
            recovered_cosine=None if not recovery else float(np.mean(recovery)),
            delivered_energy_fraction=float(np.mean([f.delivered_squared_norm/f.source_squared_norm for f in frames])),
            wall_ms=sec*1000.,sparse_map_bytes=p.sparse_map_bytes))
    return rows

def run():
    rows=[r for seed in range(11081,11087) for density in (8,64) for budget in (24,64) for r in one(seed,density,budget)]
    summary=[]
    for density in (8,64):
        for budget in (24,64):
            for mode in ARMS:
                group=[r for r in rows if (r['density'],r['budget'],r['mode'])==(density,budget,mode)]
                summary.append(dict(density=density,budget=budget,mode=mode,n=sum(r['n'] for r in group),
                    local_correct=sum(r['local_correct'] for r in group),global_correct=sum(r['global_correct'] for r in group),
                    full_combos_correct=sum(r['full_combos_correct'] for r in group),absent_branches=sum(r['absent_branches'] for r in group),
                    avg_ops=float(np.mean([r['avg_ops'] for r in group])),contacts=float(np.mean([r['contacts'] for r in group])),
                    median_wall_ms=float(np.median([r['wall_ms'] for r in group])),
                    recovered_cosine=None if mode=='flat' else float(np.mean([r['recovered_cosine'] for r in group]))))
    return dict(schema='agn.contact.transport.v1',origin='synthetic_numpy',seeds=6,train_samples_per_world=192,held_samples_per_world=192,raw=rows,summary=summary)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path);args=ap.parse_args()
    r=run();data=json.dumps(r,allow_nan=False,indent=2)+'\n'
    if args.output:args.output.write_text(data)
    else:print(data)
