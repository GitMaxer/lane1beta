"""Independent-event negative control with matched marginals to I-03 synthetic task."""
import json,time
from pathlib import Path
import numpy as np
from ziwago.scco import AdaptiveConfig,AdaptiveMesh
from ziwago.scco.core import Config,Edge
from ziwago.scco.chemistry import Actuation

def run(seed,mode):
    rng=np.random.default_rng(seed);p=36
    a=AdaptiveConfig(level1=3,level2=1,window1=1,trace_limit=16,event_limit=16,candidate_limit=32,support=5,selection=mode,sketch_bins=2048,min_lift=.22,min_trials=12,hierarchy=False)
    m=AdaptiveMesh(Config(zones=1,sources_per_zone=p,populations=p,membrane_decay=0,refractory_ticks=0),[Edge(i,i,1.35) for i in range(32)],adaptive=a,stream_ids=('a',));t0=time.perf_counter()
    for t in range(600):
        x=np.zeros((1,1,p),dtype=np.uint8);x[0,0,:6]=rng.random(6)<.12;x[0,0,6:32]=rng.random(26)<.22
        m.step(x,Actuation(m.next_tick,*[np.ones(1)]*5),stream_ids=('a',))
    return dict(seed=seed,mode=mode,contacts=len(m.graph()[0]),graph=m.graph(),seconds=time.perf_counter()-t0)

if __name__=='__main__':
    rows=[run(s,m) for m in ('legacy','repeat','predictive') for s in (211,307,401,503,601)]
    Path('results/noise_03.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
    for r in rows:print(r['mode'],r['seed'],r['contacts'])
