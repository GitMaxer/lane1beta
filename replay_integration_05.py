"""Reproduce saved outputs and graph, then exploratory bounded release curve.
Alpha=1 chosen after pilot failure; no independent confirmation claimed.
"""
import json
from pathlib import Path
from dataclasses import asdict
from types import SimpleNamespace
import numpy as np
import torch
from ziwago.scco import AdaptiveConfig,AdaptiveMesh
from ziwago.scco.core import Config,Edge
from ziwago.scco.shadow_bridge import ShadowMesh,local_actuation_from_host
from ziwago.scco.language_probe import TemporalProbe,fit_linear,metrics
from ziwago.scco.information_probe import calibrate,graph,buffered_actuation
ROOT=Path(__file__).resolve().parent

def replay(path):
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z['metadata']));records=meta['records'];r=meta['summary'];sp=z['spikes'];zs=z['zone_state'];t=z['ticks'];ids=r['classes'];pre=np.concatenate([np.arange(q['begin'],q['end']) for q in records if q['phase']=='pretrain']);cal=calibrate(sp[pre],zs[pre],64)
        assert json.loads(json.dumps(asdict(cal)))==r['calibration']
        cfg=Config(zones=3,sources_per_zone=64,populations=64);a=AdaptiveConfig(level1=8,level2=4,candidate_limit=512,selection='predictive',sketch_bins=2048)
        def fixed(edges):return ShadowMesh(cfg,edges,stream_ids=('org',),start_tick=1)
        base=[Edge(k*64+i,i,1.35) for k in range(3) for i in range(64)]
        meshes={'fixed':fixed(base),'calibrated':fixed(graph(cal,64,3,64)),'max_gain':fixed([Edge(e.source,e.target,3.) for e in base]),'selected':fixed(graph(cal,64,3,64,selected=True)),'adaptive':AdaptiveMesh(cfg,graph(cal,64,3,52),adaptive=a,stream_ids=('org',),start_tick=1),'buffered':fixed(graph(cal,64,3,64))}
        fs={k:[] for k in meshes}
        for j in range(len(t)):
            act=local_actuation_from_host(SimpleNamespace(tick_id=int(t[j]),zone_state=zs[j]))
            for k,m in meshes.items():fs[k].append(m.step(sp[j,:,None,:],buffered_actuation(act) if k=='buffered' else act,stream_ids=('org',),**({'learn':j<=pre[-1]} if k=='adaptive' else {})).activity[0].copy())
        fs={k:np.stack(v) for k,v in fs.items()}
        exact={k:int(np.all(fs[k]==z[k],axis=1).sum()) for k in fs if k!='buffered'};assert all(v==len(t) for v in exact.values());assert meshes['adaptive'].graph_digest()==r['graph_digest']
        tr=[i for i,q in enumerate(records) if q['phase']=='train'];te=[i for i,q in enumerate(records) if q['phase']=='test'];y=[q['target'] for q in records];yt=[y[i] for i in tr];ye=[y[i] for i in te]
        res={};heads=0
        for k in ('host','fixed','calibrated','max_gain','selected','adaptive','zones','adaptive_base','buffered'):
            f=fs[k] if k in fs else z[k];probe=TemporalProbe(f.shape[1],ids,seed=r['seed']+19);x=torch.stack([probe.features(f[q['end']-4:q['end']],t[q['end']-4:q['end']],binary=k!='host') for q in records]);w=fit_linear(x[tr],yt,len(ids));
            if k!='buffered':assert np.array_equal(w.numpy(),z['head_'+k]);heads+=1
            else:
                for phase,indices,labels in [('train',tr,yt),('test',te,ye)]:
                    windows=[f[records[i]['end']-4:records[i]['end']] for i in indices];res[phase]=metrics(x[indices]@w,labels);res[phase].update(active_frames=sum(int(np.any(a,axis=1).sum()) for a in windows),silent_windows=sum(not np.any(a) for a in windows),spikes_or_nonzero=sum(int(np.count_nonzero(a)) for a in windows))
        return dict(seed=r['seed'],learned=r['learned'],ticks=len(t),exact_frames=exact,exact_graph=True,exact_heads=heads,buffered=res)
if __name__=='__main__':
    torch.set_num_threads(1);rows=[]
    for path in sorted((ROOT/'results').glob('i05_seed*.npz')):
        row=replay(path);rows.append(row);print('REPLAY',row['seed'],row['learned'],row['buffered']['test'],flush=True)
    (ROOT/'results/replay_05.json').write_text(json.dumps(dict(runs=rows,notes='Buffered release is exploratory after pilot. Same saved events; no host mutation. No independent dataset confirmation.'),indent=2,allow_nan=False))
