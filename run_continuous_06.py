"""Continuous BPE token recognition, no state resets, no host weight learning.
Matched-state calibration is locked before these independent diagnostic runs.
"""
import argparse,json,sys,time,hashlib
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tests'))
from test_scco_integration import reduced,differences
from run_integration_06 import MODES
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.scco.core import Config,Edge
from ziwago.scco.shadow_bridge import ShadowMesh,local_actuation_from_host
from ziwago.scco import AdaptiveConfig,AdaptiveMesh
from ziwago.scco.language_probe import TemporalProbe,fit_linear,metrics

def run(seed,assets,mode,dwell):
    start=time.perf_counter();torch.set_num_threads(1)
    data=json.loads((ROOT/'results/corpus_05.json').read_text());ids=data['target_ids']
    for name in ('vocab.json','merges.txt'):assert hashlib.sha256((assets/name).read_bytes()).hexdigest()==data['audit'][name]['sha256']
    enc=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed)
    c=reduced(seed,3,64);c.learning_enabled=False;c.life.cfg.ticks_per_token=dwell;MODES[mode].apply_fresh(c)
    cfg=Config(zones=3,sources_per_zone=64,populations=64)
    ad=AdaptiveConfig(level1=8,level2=4,candidate_limit=512,selection='predictive',sketch_bins=2048)
    edges=[Edge(z*64+j,j,1.35) for z in range(3) for j in range(64)]
    meshes={'fixed':ShadowMesh(cfg,edges,stream_ids=('org',),start_tick=1),'adaptive':AdaptiveMesh(cfg,[e for e in edges if e.target<52],adaptive=ad,stream_ids=('org',),start_tick=1)}
    rng=np.random.default_rng(seed+700);records=[];t=[];sp=[];chem=[];h=[];out={k:[] for k in meshes};vsa=[]
    vectors={tid:F.normalize(enc.project_token_to_cortex(tid),dim=0) for phase in ('train','test') for r in data['rows'][phase] for tid in r['ids']}
    for phase in ('train','test'):
        for idx in rng.permutation(len(data['rows'][phase])):
            r=data['rows'][phase][idx];begin=len(t)
            for tid in r['ids']:
                x=vectors[tid];result=c.life.present(c,x,plastic_override=False)
                for f in result.zone_event_frames:
                    tick=int(f.tick_id);assert tick==len(t)+1==f.chemistry.tick_id
                    spikes=f.spikes_by_zone.detach().cpu().numpy()[:,0].copy();zs=f.chemistry.zone_state.detach().cpu().numpy().copy()
                    t.append(tick);sp.append(spikes);chem.append(zs);h.append(f.mesh_activity.detach().cpu().numpy()[0].copy())
            vsa.append(vectors[r['ids'][-1]].numpy().copy());records.append(dict(phase=phase,idx=int(idx),target=r['target'],begin=begin,end=len(t)))
        print('I06 CONT',seed,mode,phase,len(t),flush=True)
    # Offline replay never touches host; freeze SEM at train/test boundary.
    snap=c.export_runtime_state();t=np.array(t);sp=np.stack(sp);chem=np.stack(chem);h=np.stack(h)
    train_end=next(r['begin'] for r in records if r['phase']=='test')
    for j in range(len(t)):
        act=local_actuation_from_host(SimpleNamespace(tick_id=int(t[j]),zone_state=chem[j]))
        for key,m in meshes.items():out[key].append(m.step(sp[j,:,None,:],act,stream_ids=('org',),**({'learn':j<train_end} if key=='adaptive' else {})).activity[0].copy())
    assert not differences(snap,c.export_runtime_state())
    fs={k:np.stack(v) for k,v in out.items()};fs['host']=h;fs['spikes']=sp.reshape(len(t),-1);fs['adaptive_base']=fs['adaptive'].copy();fs['adaptive_base'][:,52:]=0
    tr=[i for i,r in enumerate(records) if r['phase']=='train'];te=[i for i,r in enumerate(records) if r['phase']=='test'];y=[r['target'] for r in records];yt=[y[i] for i in tr];ye=[y[i] for i in te];results={}
    def score(x):
        mu=x[tr].mean(0);sd=x[tr].std(0,unbiased=False).clamp_min(1e-4);x=((x-mu)/sd).clamp(-12,12);w=fit_linear(x[tr],yt,len(ids));return dict(train=metrics(x[tr]@w,yt),test=metrics(x[te]@w,ye))
    results['vsa']=score(torch.from_numpy(np.stack(vsa)))
    for key,f in fs.items():
        probe=TemporalProbe(f.shape[-1],ids,seed=seed+19);x=torch.stack([probe.features(f[r['end']-dwell:r['end']],t[r['end']-dwell:r['end']],binary=key!='host') for r in records]);raw=torch.from_numpy(np.stack([f[r['end']-dwell:r['end']].reshape(-1) for r in records]).astype(np.float32));res=score(raw);res['temporal']=score(x)
        for ph,ind in [('train',tr),('test',te)]:
            windows=[f[records[i]['end']-dwell:records[i]['end']] for i in ind];res[ph]['active_frames']=sum(int(np.any(a!=0,axis=1).sum()) for a in windows);res[ph]['events']=sum(int(np.count_nonzero(a)) for a in windows)
        results[key]=res
    outrow=dict(seed=seed,mode=mode,dwell=dwell,ticks=len(t),train_end=train_end,results=results,graph=meshes['adaptive'].graph(),graph_digest=meshes['adaptive'].graph_digest(),phase=c.chemistry.phase,host_unchanged_offline=True,seconds=time.perf_counter()-start)
    np.savez_compressed(ROOT/'results'/f'continuous06_{seed}_{mode}.npz',metadata=np.array(json.dumps(dict(records=records,summary=outrow),allow_nan=False)),ticks=t,zone_state=chem,spikes=sp,**{k:v for k,v in fs.items() if k!='spikes'})
    print('I06 CONT RESULT',seed,mode,{k:round(v['test']['accuracy'],3) for k,v in results.items()},flush=True);return outrow

def task(a):return run(*a)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[509,607,701]);p.add_argument('--dwell',type=int,default=12);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    jobs=[(s,a.assets,m,a.dwell) for s in a.seeds for m in ('legacy','center_fast_gain')]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:out=list(pool.map(task,jobs))
    (ROOT/'results/continuous_06.json').write_text(json.dumps({'runs':out},indent=2,allow_nan=False))
