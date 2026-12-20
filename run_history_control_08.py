"""Same controlled sequences and full-prefix fixed BSSC baseline (no SEM)."""
import json
from pathlib import Path
import numpy as np
import torch
from ziwago.scco.core import Config,Edge
from ziwago.scco.shadow_bridge import ShadowMesh
from ziwago.scco.functional_credit import PredictionLedger,score
from replay_integration_06 import act
ROOT=Path(__file__).resolve().parent

def run(seed):
    rng=np.random.default_rng(seed);a,b,c,d,e,u,v,other=map(int,rng.permutation(8));cfg=Config(zones=2,sources_per_zone=8,populations=17,refractory_ticks=0)
    net=ShadowMesh(cfg,[Edge(i,i,3.) for i in range(8)],stream_ids=('org',),start_tick=1);chem=np.array([[.8,.25,0],[.8,.25,0]])
    ledger=PredictionLedger(8,2,capacity=260)
    def tick(ids=()):
        x=np.zeros((2,1,8),dtype=np.uint8);x[0,0,list(ids)]=1
        return net.step(x,act(net.next_tick,chem),stream_ids=('org',)).activity[0,:8].copy()
    for phase,n in enumerate([80,80,100]):
        for y in rng.permutation([0]*(n//2)+[1]*(n//2)):
            prefix=[tick([a if y==0 else b,d,e])];gap=int(rng.choice([1,2,3])) if phase==2 else 2
            for _ in range(gap-1):prefix.append(tick())
            prefix.append(tick([c]));i=len(ledger.receipts);ledger.commit(i,net.next_tick-1,np.max(prefix,axis=0)[None,:])
            for _ in range(7):tick()
            tick([u if y==0 else v]);ledger.resolve(i,net.next_tick-1,int(y))
            for _ in range(7):tick()
    rows=list(ledger.receipts);return dict(seed=seed,ticks=net.next_tick-1,metrics=score(rows[:160],rows[160:],list(range(8)),2,l2=.1))
if __name__=='__main__':
    torch.set_num_threads(1);runs=[run(s) for s in [211,313,419,523,631]]
    (ROOT/'results/history_control_08.json').write_text(json.dumps({'runs':runs},indent=2));print([(r['seed'],r['metrics']['accuracy']) for r in runs])
