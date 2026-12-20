"""Post-hoc gain-3 SEM comparison on existing calibrated continuous traces.
Same base-port budget for the fixed comparator, freeze growth before test.
"""
from pathlib import Path
import json
import numpy as np
import torch
from replay_integration_06 import CFG,fresh,wiring,act
from ziwago.scco import AdaptiveConfig,AdaptiveMesh
from ziwago.scco.language_probe import TemporalProbe,fit_linear,metrics
ROOT=Path(__file__).resolve().parent

def run(path):
    with np.load(path,allow_pickle=False) as z:
        m=json.loads(z['metadata'].item());s=m['summary'];records=m['records'];d=s['dwell'];ticks=z['ticks'];sp=z['spikes'];chem=z['zone_state'];n=s['train_end'];train=[i for i,r in enumerate(records) if r['phase']=='train'];test=[i for i,r in enumerate(records) if r['phase']=='test'];y=[r['target'] for r in records];yt=[y[i] for i in train];ye=[y[i] for i in test];k=len(set(y));ids=list(range(k));ad=AdaptiveConfig(level1=8,level2=4,candidate_limit=512,selection='predictive',sketch_bins=2048)
        edges=[e for e in wiring(3.) if e.target<52];nets={'fixed52':fresh(edges),'adaptive':AdaptiveMesh(CFG,edges,adaptive=ad,stream_ids=('org',),start_tick=1)};streams={key:[] for key in nets}
        for j,(t,a,c) in enumerate(zip(ticks,sp,chem)):
            q=act(t,c)
            for key,net in nets.items():streams[key].append(net.step(a[:,None,:],q,stream_ids=('org',),**({'learn':j<n} if key=='adaptive' else {})).activity[0].copy())
        streams={key:np.stack(val) for key,val in streams.items()};streams['adaptive_no_sem']=streams['adaptive'].copy();streams['adaptive_no_sem'][:,52:]=0
        assert np.array_equal(streams['fixed52'],streams['adaptive_no_sem'])
        def score(x):
            mu=x[train].mean(0);sd=x[train].std(0,unbiased=False).clamp_min(1e-4);x=((x-mu)/sd).clamp(-12,12);w=fit_linear(x[train],yt,k);return metrics(x[test]@w,ye)
        res={}
        for key,f in streams.items():
            probe=TemporalProbe(64,ids,seed=s['seed']+19);windows=[f[r['end']-d:r['end']] for r in records];features=torch.stack([probe.features(a,ticks[r['end']-d:r['end']],binary=True) for a,r in zip(windows,records)]);raw=torch.from_numpy(np.stack(windows).reshape(len(windows),-1).astype(np.float32));res[key]={'raw':score(raw),'temporal':score(features),'active_frames':sum(int(np.any(windows[i]!=0,axis=1).sum()) for i in test),'events':sum(int(np.count_nonzero(windows[i])) for i in test)}
        return dict(file=path.name,seed=s['seed'],results=res,graph=nets['adaptive'].graph(),graph_digest=nets['adaptive'].graph_digest(),sem_test_events=int(streams['adaptive'][n:,52:].sum()),base_identical=True)
if __name__=='__main__':
    torch.set_num_threads(1);out=[]
    for path in sorted((ROOT/'results').glob('continuous06_*_center_fast_gain.npz')):
        r=run(path);out.append(r);print(path.name,{k:round(v['temporal']['accuracy'],3) for k,v in r['results'].items()},r['sem_test_events'],flush=True)
    (ROOT/'results/sem_06.json').write_text(json.dumps({'runs':out},indent=2,allow_nan=False))
