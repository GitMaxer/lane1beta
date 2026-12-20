"""Replays actual captured cortical frames; controls isolate source and qualification loss.
No host is instantiated. The neutral-chemistry variant is diagnostic, not deployable physiology.
"""
import json,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from ziwago.scco import AdaptiveConfig,AdaptiveMesh,save_memory,load_memory
from ziwago.scco.core import Config,Edge
from ziwago.scco.chemistry import Actuation
from ziwago.scco.shadow_bridge import ShadowMesh,local_actuation_from_host
from ziwago.scco.language_probe import TemporalProbe,metrics
ROOT=Path(__file__).resolve().parent


def analyze(path):
    with np.load(path,allow_pickle=False) as d:
        m=json.loads(str(d['metadata'].item())); seed,p,z=m['seed'],m['width'],m['zones'];a=AdaptiveConfig(**m['adaptive']);cfg=Config(zones=z,sources_per_zone=p,populations=p)
        # Read arrays once; indexing an NPZ member decompresses the whole member.
        arrays={k:d[k] for k in ('ticks','spikes','zone_state','host','fixed','adaptive')};ticks=arrays['ticks']
        def edges(n):return [Edge(i*p+j,j,1.35) for i in range(z) for j in range(n)]
        def meshes():return (ShadowMesh(cfg,edges(p),stream_ids=('organism',),start_tick=1),AdaptiveMesh(cfg,edges(p-a.level1-a.level2),adaptive=a,stream_ids=('organism',),start_tick=1),ShadowMesh(cfg,edges(p),stream_ids=('organism',),start_tick=1))
        f,s,n=meshes(); neural={k:[] for k in ('host','fixed','adaptive','neutral','zone_sources')}; rows=[];cursor=0;prev=None; exact=[0,0]; graph=None
        for row in m['rows']:
            phase=row['phase'];length=row['last_tick']-row['first_tick']+1
            if m['reset_phases'] and prev and prev!=phase:
                with tempfile.TemporaryDirectory() as td:
                    mem=Path(td)/'mem.json';save_memory(s,mem);f,s,n=meshes();load_memory(s,mem)
            if prev=='calibration' and phase!='calibration':graph=s.graph_digest()
            start=cursor;prev=phase
            for i in range(start,start+length):
                tick=int(ticks[i]);sp=arrays['spikes'][i];snap=SimpleNamespace(tick_id=tick,zone_state=arrays['zone_state'][i]);act=local_actuation_from_host(snap)
                r=f.step(sp,act,stream_ids=('organism',)).activity[0];v=s.step(sp,act,stream_ids=('organism',),learn=phase=='calibration').activity[0];w=n.step(sp,Actuation(tick,*[np.ones(z)]*5),stream_ids=('organism',)).activity[0]
                exact[0]+=int(np.array_equal(r,arrays['fixed'][i]));exact[1]+=int(np.array_equal(v,arrays['adaptive'][i]))
                for key,val in zip(neural,(arrays['host'][i],r,v,w,sp[:,0,:].reshape(-1))):neural[key].append(val.copy())
            cursor+=length;rows.append((row,start,cursor))
        assert cursor==len(ticks) and exact==[cursor,cursor] and graph==s.graph_digest()==m['graph_digest'] and s.graph()==m['graph']
        neural={k:np.stack(v) for k,v in neural.items()}; diagnostics={}
        # Same features and independent readout; all probes fit only training prefixes.
        for mode,values in neural.items():
            for window in ('prefix','subject','last'):
                loop=TemporalProbe(values.shape[1],m['token_ids'],seed=seed+19);train=[];test=[];yt=[];ye=[]
                for row,start,end in rows:
                    if row['phase']=='calibration':continue
                    if window=='subject':end=start+4
                    elif window=='last':start=end-4
                    feat=loop.features(values[start:end],ticks[start:end],binary=mode!='host')
                    if row['phase']=='train':train.append(feat);yt.append(row['target'])
                    else:test.append(feat);ye.append(row['target'])
                train=torch.stack(train);test=torch.stack(test);loop.fit(train,[m['token_ids'][i] for i in yt]);logits=loop.logits(test)
                if window=='prefix' and mode in ('host','fixed','adaptive'):
                    assert np.array_equal(loop.weights.numpy(),d['head_'+mode+'_prefix'])
                diagnostics[mode+'_'+window]=dict(train=metrics(loop.logits(train),yt),test=metrics(logits,ye),nonzero_test=int((test.norm(dim=1)>0).sum()))
        phase_stats={}
        for phase in ('calibration','train','test'):
            idx=np.concatenate([np.arange(start,end) for row,start,end in rows if row['phase']==phase]);zs=arrays['zone_state'][idx];release=zs[:,:,0]/(1+(zs[:,:,1]/.35)**2)
            phase_stats[phase]=dict(ticks=len(idx),mean_atp=float(zs[:,:,0].mean()),mean_ado=float(zs[:,:,1].mean()),mean_release=float(release.mean()),source_spikes=int(arrays['spikes'][idx].sum()),sem_spikes=int(arrays['adaptive'][idx,p-a.level1-a.level2:].sum()),outputs={k:dict(nonzero_frames=int(np.count_nonzero(v[idx].any(axis=1))),nonzero_values=int(np.count_nonzero(v[idx]))) for k,v in neural.items()})
        return dict(seed=seed,reset_phases=m['reset_phases'],ticks=cursor,exact_fixed=exact[0],exact_adaptive=exact[1],exact_graph=True,exact_prefix_heads=True,phase_stats=phase_stats,diagnostics=diagnostics)

if __name__=='__main__':
    torch.set_num_threads(1);results=[]
    for path in sorted((ROOT/'results').glob('i04_language_*seed*.npz')):
        row=analyze(path);results.append(row);print(path.name, {k:round(v['test']['accuracy'],3) for k,v in row['diagnostics'].items()},flush=True)
    (ROOT/'results/diagnostics_04.json').write_text(json.dumps(dict(runs=results,notes='Neutral ATP/ADO only for offline fixed BSSC; source probe sees all zone events, no neutral host re-run. Phase reset uses fresh host with same initial parameters and cold SEM graph.'),indent=2,allow_nan=False))
