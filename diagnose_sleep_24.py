"""Classify missed source events by actual pre-tick refractory/threshold state."""
from pathlib import Path
import json,numpy as np
from types import SimpleNamespace
from ziwago.scco.shadow_bridge import local_actuation_from_host
from ziwago.scco.state_compilation import receptor_reserve
R=Path(__file__).resolve().parent/'results'
runs=json.loads((R/'sleep_compilation_24.json').read_text())['runs'];out=[]
for run in runs:
    seed=run['seed'];src=np.array(run['sources']);zone=src//64
    for mode,branch in run['branches'].items():
        with np.load(R/f'sleepcomp24_{seed}_{mode}.npz',allow_pickle=False) as z:
            raw=z['raw'];s=z['spikes'].reshape(len(raw),-1)[:,src];assert np.array_equal(s,raw);t=z['ticks'];ch=z['zone_state'];base={k:z[k] for k in ('standard','reserve')}
        begin=run['prefix_ticks']+branch['rest_ticks']
        for k,expected in base.items():
            v=np.zeros(len(src));ref=np.zeros(len(src),int);stats=dict(seed=seed,mode=mode,compiler=k,input=0,output=0,miss_refractory=0,miss_threshold=0,extra_without_source=0)
            for i,(tick,x,c) in enumerate(zip(t,raw,ch)):
                q=local_actuation_from_host(SimpleNamespace(tick_id=int(tick),zone_state=c));q=receptor_reserve(q) if k=='reserve' else q
                e=ref==0;v=np.where(e,np.clip(.7*v+3.*x*q.release[zone],-2,4),0.);f=e&(v>=q.threshold[zone]);assert np.array_equal(f,expected[i]);
                if i>=begin:
                    stats['input']+=int(x.sum());stats['output']+=int(f.sum());stats['miss_refractory']+=int((x.astype(bool)&~e).sum());stats['miss_threshold']+=int((x.astype(bool)&e&~f).sum());stats['extra_without_source']+=int((f&~x.astype(bool)).sum())
                v[f]=0;ref=np.maximum(0,ref-1);ref[f]=2
            assert stats['input']-stats['output']==stats['miss_refractory']+stats['miss_threshold']-stats['extra_without_source'];out.append(stats)
(R/'sleep_diagnostic_24.json').write_text(json.dumps({'runs':out},indent=2));print(json.dumps(out,indent=2))
