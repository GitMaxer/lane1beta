"""Exact replay of I-21 temporal traces from host events and chemical snapshots."""
from pathlib import Path
import json
import numpy as np
from replay_integration_06 import CFG,wiring,act
from ziwago.scco import AdaptiveConfig,AdaptiveMesh
from ziwago.scco.shadow_bridge import ShadowMesh
ROOT=Path(__file__).resolve().parent

def verify(path,expected):
    with np.load(path,allow_pickle=False) as z:
        ticks=z['ticks'];sp=z['spikes'];chem=z['zone_state'];a=z['fixed'];b=z['sem']
        assert np.all(np.diff(ticks)==1) and np.all((sp==0)|(sp==1))
        edges=[e for e in wiring(3.) if e.target<52];start=int(ticks[0]);f=ShadowMesh(CFG,edges,stream_ids=('org',),start_tick=start)
        s=AdaptiveMesh(CFG,edges,adaptive=AdaptiveConfig(level1=8,level2=4,candidate_limit=512,selection='predictive',sketch_bins=2048,sem_release_power=.25),stream_ids=('org',),start_tick=start)
        for j,(t,x,c) in enumerate(zip(ticks,sp,chem)):
            q=act(t,c);assert np.array_equal(f.step(x[:,None,:],q,stream_ids=('org',)).activity[0],a[j]);assert np.array_equal(s.step(x[:,None,:],q,stream_ids=('org',),learn=j<576).activity[0],b[j]);assert np.array_equal(a[j,:52],b[j,:52])
        assert s.graph_digest()==expected['graph_digest']
        return dict(seed=expected['seed'],matched_frames=2*len(ticks),graph_equal=True)
if __name__=='__main__':
    runs=json.loads((ROOT/'results'/'temporal_21.json').read_text())['runs'];r=[verify(ROOT/'results'/f'temporal21_{x["seed"]}.npz',x) for x in runs];(ROOT/'results'/'replay_temporal_21.json').write_text(json.dumps({'runs':r},indent=2));print(r)
