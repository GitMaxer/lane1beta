"""Verify branch traces and test fixed BSSC chemistry ablations on continuous traces.
All fitted parameters use training observations only. Neutral chemistry is a diagnostic.
"""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import torch
from ziwago.scco.core import Config,Edge
from ziwago.scco.shadow_bridge import ShadowMesh,local_actuation_from_host
from ziwago.scco.chemistry import Actuation
from ziwago.scco.information_probe import buffered_actuation,calibrate,graph
from ziwago.scco.language_probe import TemporalProbe,fit_linear,metrics
from ziwago.scco import AdaptiveConfig,AdaptiveMesh
ROOT=Path(__file__).resolve().parent
CFG=Config(zones=3,sources_per_zone=64,populations=64)
def fresh(edges):return ShadowMesh(CFG,edges,stream_ids=('org',),start_tick=1)
def wiring(w):return [Edge(z*64+j,j,w) for z in range(3) for j in range(64)]
def act(t,z):return local_actuation_from_host(SimpleNamespace(tick_id=int(t),zone_state=z))
def branch(path):
    with np.load(path,allow_pickle=False) as z:
        ticks=z['full_ticks'];sp=z['full_spikes'];chem=z['full_zone_state'];matched=0
        for i in range(len(ticks)):
            for k,w in (('fixed',1.35),('gain3',3.)):
                m=fresh(wiring(w));seq=np.stack([m.step(s[:,None,:],act(t,c),stream_ids=('org',)).activity[0] for t,s,c in zip(ticks[i],sp[i],chem[i])]);expected=z[k][i]
                assert np.array_equal(seq[-len(expected):],expected),(path,i,k);matched+=len(expected)
        return {'file':path.name,'matched_frames':matched}
def continuous(path):
    with np.load(path,allow_pickle=False) as z:
        m=json.loads(z['metadata'].item());s=m['summary'];records=m['records'];d=s['dwell'];ticks=z['ticks'];sp=z['spikes'];chem=z['zone_state'];n=s['train_end'];train=[i for i,r in enumerate(records) if r['phase']=='train'];test=[i for i,r in enumerate(records) if r['phase']=='test'];y=[r['target'] for r in records];yt=[y[i] for i in train];ye=[y[i] for i in test];k=len(set(y));ids=list(range(k));cal=calibrate(sp[:n],chem[:n],64);ad=AdaptiveConfig(level1=8,level2=4,candidate_limit=512,selection='predictive',sketch_bins=2048)
        nets={'fixed':fresh(wiring(1.35)),'gain3':fresh(wiring(3.)),'buffered3':fresh(wiring(3.)),'selected_buffered':fresh(graph(cal,64,3,64,selected=True)),'neutral':fresh(wiring(1.35)),'adaptive':AdaptiveMesh(CFG,[e for e in wiring(1.35) if e.target<52],adaptive=ad,stream_ids=('org',),start_tick=1)};streams={key:[] for key in nets};rs=[]
        for j,(t,a,c) in enumerate(zip(ticks,sp,chem)):
            q=act(t,c);rs.append(q.release)
            for key,net in nets.items():
                qual=buffered_actuation(q) if key in ('buffered3','selected_buffered') else Actuation(int(t),*(np.ones(3) for _ in range(5))) if key=='neutral' else q
                streams[key].append(net.step(a[:,None,:],qual,stream_ids=('org',),**({'learn':j<n} if key=='adaptive' else {})).activity[0].copy())
        streams={key:np.stack(val) for key,val in streams.items()};assert np.array_equal(streams['fixed'],z['fixed']);assert np.array_equal(streams['adaptive'],z['adaptive']);assert nets['adaptive'].graph_digest()==s['graph_digest']
        def score(x):
            mu=x[train].mean(0);sd=x[train].std(0,unbiased=False).clamp_min(1e-4);x=((x-mu)/sd).clamp(-12,12);w=fit_linear(x[train],yt,k);return metrics(x[test]@w,ye)
        res={}
        for key,f in streams.items():
            probe=TemporalProbe(64,ids,seed=s['seed']+19);windows=[f[r['end']-d:r['end']] for r in records];features=torch.stack([probe.features(a,ticks[r['end']-d:r['end']],binary=True) for a,r in zip(windows,records)]);raw=torch.from_numpy(np.stack(windows).reshape(len(windows),-1).astype(np.float32));res[key]={'raw':score(raw),'temporal':score(features),'active_frames':sum(int(np.any(windows[i]!=0,axis=1).sum()) for i in test),'events':sum(int(np.count_nonzero(windows[i])) for i in test)}
        return dict(file=path.name,seed=s['seed'],mode=s['mode'],release_train=float(np.mean(rs[:n])),release_test=float(np.mean(rs[n:])),end_atp=chem[-1,:,0].tolist(),end_ado=chem[-1,:,1].tolist(),results=res,matched_frames=2*len(ticks),graph_equal=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['branch','continuous'],required=True);a=p.parse_args();torch.set_num_threads(1)
    files=sorted((ROOT/'results').glob('i06_*.npz' if a.mode=='branch' else 'continuous06_*.npz'));out=[]
    for path in files:
        r=(branch if a.mode=='branch' else continuous)(path);out.append(r);print(path.name,r['matched_frames'],{k:round(v['temporal']['accuracy'],3) for k,v in r.get('results',{}).items()},flush=True)
    (ROOT/'results'/f'replay_{a.mode}_06.json').write_text(json.dumps({'runs':out},indent=2,allow_nan=False))
