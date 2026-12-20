"""Controlled next-event task: identical final base pulse, different preceding cause.
No target event enters prediction. SEM learns without labels; decoder trained after growth.
This isolates memory at a single-tick decision, not superiority over longer history.
"""
import json
from pathlib import Path
import numpy as np
import torch
from types import SimpleNamespace
from ziwago.scco import AdaptiveConfig,AdaptiveMesh
from ziwago.scco.core import Config,Edge
from ziwago.scco.shadow_bridge import local_actuation_from_host
from ziwago.scco.language_probe import fit_linear,metrics
ROOT=Path(__file__).resolve().parent

def run(seed,power,tdr=True):
    rng=np.random.default_rng(seed);a,b,c,u,v,noise=map(int,rng.permutation(6));cfg=Config(zones=2,sources_per_zone=6,populations=10,refractory_ticks=0)
    net=AdaptiveMesh(cfg,[Edge(i,i,3.) for i in range(6)],adaptive=AdaptiveConfig(level1=2,level2=2,window1=5,window2=16,candidate_limit=32,selection='predictive',sketch_bins=128,min_lift=.12,sem_release_power=power,tdr=tdr,hierarchy=False),stream_ids=('org',))
    def tick(i,learn):
        x=np.zeros((2,1,6),dtype=np.uint8)
        if i is not None:x[0,0,i]=1
        act=local_actuation_from_host(SimpleNamespace(tick_id=net.next_tick,zone_state=np.array([[.8,.25,0],[.8,.25,0]])))
        return net.step(x,act,stream_ids=('org',),learn=learn).activity[0].copy()
    def episode(y,gap,learn):
        prefix=[tick(a if y==0 else b,learn)]
        for _ in range(gap-1):prefix.append(tick(None,learn))
        f=tick(c,learn);prefix.append(f)
        for _ in range(7):tick(None,learn)
        # Only after the prediction boundary is the actual next event revealed.
        tick(u if y==0 else v,learn)
        for _ in range(7):tick(None,learn)
        return f,np.stack(prefix)[:,:6].sum(0)
    def labels(n):return rng.permutation([0]*(n//2)+[1]*(n//2)).tolist()
    for y in labels(80):episode(y,2,True)
    graph=net.graph();digest=net.graph_digest();ytr=labels(48);tr=[episode(y,2,False) for y in ytr];xtr=np.stack([r[0] for r in tr]);ptr=np.stack([r[1] for r in tr]);yte=labels(60);gaps=rng.choice([1,2,3],len(yte));te=[episode(y,int(g),False) for y,g in zip(yte,gaps)];xte=np.stack([r[0] for r in te]);pte=np.stack([r[1] for r in te])
    assert net.graph_digest()==digest and np.array_equal(xtr[:,:6],np.broadcast_to(xtr[0,:6],xtr[:,:6].shape)) and np.array_equal(xte[:,:6],np.broadcast_to(xtr[0,:6],xte[:,:6].shape))
    def score(a,b):
        w=fit_linear(torch.tensor(a,dtype=torch.float32),ytr,2);return metrics(torch.tensor(b,dtype=torch.float32)@w,yte)
    return dict(seed=seed,power=power,tdr=tdr,graph=graph,events=int(xte[:,6:].sum()),full=score(xtr,xte),base_only=score(xtr[:,:6],xte[:,:6]),full_prefix_base=score(ptr,pte),ticks=net.next_tick)
if __name__=='__main__':
    torch.set_num_threads(1);out=[]
    for seed in [13,29,53,71,97]:
        for power,tdr in [(1.,True),(.25,True),(.25,False)]:
            r=run(seed,power,tdr);out.append(r);print(seed,power,tdr,r['full']['accuracy'],r['events'],r['graph'],flush=True)
    (ROOT/'results/motif_07.json').write_text(json.dumps({'runs':out},indent=2,allow_nan=False))
