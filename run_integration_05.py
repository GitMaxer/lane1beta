"""I-05: document-disjoint six-token recognition, reduced actual host.
Separate fresh hosts with/without existing local and apical recognition learning.
Offline compiler calibration uses pretraining frames only, no test or labels.
Not next-token prediction, not a production language decoder.
"""
import argparse,json,sys,time,hashlib
from pathlib import Path
from dataclasses import asdict
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tests'))
from test_scco_integration import reduced,differences
from ziwago.app import tokenizer
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.scco import AdaptiveConfig,AdaptiveMesh
from ziwago.scco.core import Config,Edge
from ziwago.scco.shadow_bridge import ShadowMesh,local_actuation_from_host
from ziwago.scco.language_probe import TemporalProbe,fit_linear,metrics
from ziwago.scco.information_probe import calibrate,graph


def run(seed,learned,assets,epochs=2):
    start=time.perf_counter();torch.set_num_threads(1)
    data=json.loads((ROOT/'results/corpus_05.json').read_text()); ids=data['target_ids']; k=len(ids)
    vp=assets/'vocab.json';mp=assets/'merges.txt'
    for p in (vp,mp):assert hashlib.sha256(p.read_bytes()).hexdigest()==data['audit'][p.name]['sha256']
    tokenizer._init_bpe_worker(str(vp),str(mp))
    c=reduced(seed,3,64); c.learning_enabled=bool(learned)
    c.vsa_encoder=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);c._vec64_cache={}
    rng=np.random.default_rng(seed+700)
    orders=[]
    for _ in range(epochs):orders.append(('pretrain',rng.permutation(len(data['rows']['train'])).tolist()))
    for phase in ('train','test'):orders.append((phase,rng.permutation(len(data['rows'][phase])).tolist()))
    records=[];spikes=[];states=[];host=[];ticks=[];vsa=[];learn_stats=[]
    for phase,order in orders:
        learning=learned and phase=='pretrain';c.learning_enabled=bool(learning)
        for idx in order:
            row=data['rows']['test' if phase=='test' else 'train'][idx];begin=len(ticks);vec=[]
            for i,tid in enumerate(row['ids']):
                x=F.normalize(c.get_vec64(tid),dim=0);vec.append(x.numpy().copy());out=c.life.present(c,x,plastic_override=learning)
                for f in out.zone_event_frames:
                    assert f.tick_id==len(ticks)+1==f.chemistry.tick_id
                    ticks.append(int(f.tick_id));spikes.append(f.spikes_by_zone.detach().cpu().numpy()[:,0].copy());states.append(f.chemistry.zone_state.detach().cpu().numpy().copy());host.append(f.mesh_activity.detach().cpu().numpy()[0].copy())
                if learning and i==2:
                    stat=c.spiking_language_loop.learn(out,tid,ids)
                    learn_stats.append({key:stat.get(key) for key in ('updated','loss','apical_error_norm','mesh_update_norm','mesh_credit_event_ticks','readout_update_norm')})
            assert len(ticks)-begin==12
            records.append(dict(phase=phase,idx=idx,target=row['target'],source=row['source'],begin=begin,end=len(ticks)));vsa.append(np.stack(vec))
        print('CAPTURE',seed,learned,phase,len(ticks),flush=True)
    original=c.export_runtime_state(); sp=np.stack(spikes);zs=np.stack(states);h=np.stack(host);t=np.array(ticks);v=np.stack(vsa)
    pre=np.concatenate([np.arange(r['begin'],r['end']) for r in records if r['phase']=='pretrain']); cal=calibrate(sp[pre],zs[pre],64)
    cfg=Config(zones=3,sources_per_zone=64,populations=64); a=AdaptiveConfig(level1=8,level2=4,candidate_limit=512,selection='predictive',sketch_bins=2048)
    def fixed(edges):return ShadowMesh(cfg,edges,stream_ids=('org',),start_tick=1)
    base=[Edge(z*64+i,i,1.35) for z in range(3) for i in range(64)]
    cap=[Edge(e.source,e.target,3.) for e in base]
    meshes={'fixed':fixed(base),'calibrated':fixed(graph(cal,64,3,64)),'max_gain':fixed(cap),'selected':fixed(graph(cal,64,3,64,selected=True)), 'adaptive':AdaptiveMesh(cfg,graph(cal,64,3,52),adaptive=a,stream_ids=('org',),start_tick=1)}
    frames={key:[] for key in meshes}
    for j in range(len(t)):
        act=local_actuation_from_host(SimpleNamespace(tick_id=int(t[j]),zone_state=zs[j]));x=sp[j,:,None,:]
        for name,m in meshes.items():
            frame=m.step(x,act,stream_ids=('org',),**({'learn':j<=pre[-1]} if name=='adaptive' else {}));frames[name].append(frame.activity[0].copy())
    fs={key:np.stack(val) for key,val in frames.items()};fs['host']=h;fs['zones']=sp.reshape(len(sp),-1);fs['adaptive_base']=fs['adaptive'].copy();fs['adaptive_base'][:,52:]=0
    tr=[i for i,r in enumerate(records) if r['phase']=='train'];te=[i for i,r in enumerate(records) if r['phase']=='test'];y=[r['target'] for r in records];yt=[y[i] for i in tr];ye=[y[i] for i in te]
    results={};heads={}
    def score(name,x):
        w=fit_linear(x[tr],yt,k,steps=250,lr=.08,l2=.001);heads[name]=w.numpy();results[name]=dict(train=metrics(x[tr]@w,yt),test=metrics(x[te]@w,ye))
    score('vsa',torch.from_numpy(v[:,2]));score('prefix_vsa',torch.from_numpy(v[:,:2].reshape(len(v),-1)))
    for mode,f in fs.items():
        probe=TemporalProbe(f.shape[1],ids,seed=seed+19)
        x=torch.stack([probe.features(f[r['end']-4:r['end']],t[r['end']-4:r['end']],binary=mode!='host') for r in records]);score(mode,x)
        raw=torch.from_numpy(np.stack([f[r['end']-4:r['end']].reshape(-1) for r in records]).astype(np.float32));score(mode+'_raw',raw)
        for phase,indices in [('train',tr),('test',te)]:
            windows=[f[records[i]['end']-4:records[i]['end']] for i in indices];results[mode][phase]['silent_windows']=sum(not np.any(x) for x in windows);results[mode][phase]['active_frames']=sum(int(np.any(x,axis=1).sum()) for x in windows);results[mode][phase]['spikes_or_nonzero']=sum(int(np.count_nonzero(x)) for x in windows)
    assert not differences(original,c.export_runtime_state())
    res=dict(seed=seed,learned=learned,epochs=epochs,ticks=len(t),classes=ids,calibration=asdict(cal),results=results,graph=meshes['adaptive'].graph(),graph_digest=meshes['adaptive'].graph_digest(),learn_updates=len(learn_stats),learn_nonzero_mesh=sum(float(s['mesh_update_norm'] or 0)>0 for s in learn_stats),learn_credit_ticks=sum(int(s['mesh_credit_event_ticks'] or 0) for s in learn_stats),learn_mean_loss=float(np.mean([s['loss'] for s in learn_stats])) if learn_stats else None,host_unchanged_offline=True)
    name=f'i05_seed{seed}_{"learn" if learned else "frozen"}'
    np.savez_compressed(ROOT/'results'/f'{name}.npz',metadata=np.array(json.dumps(dict(records=records,summary=res),allow_nan=False)),ticks=t,spikes=sp,zone_state=zs,vsa=v,**fs,**{'head_'+key:val for key,val in heads.items()})
    res['seconds']=time.perf_counter()-start;res['trace']=name+'.npz';(ROOT/'results'/f'{name}.json').write_text(json.dumps(res,indent=2,allow_nan=False));print('RESULT',seed,learned,{m:round(v['test']['accuracy'],3) for m,v in results.items()},flush=True);return res

def task(args):return run(*args)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[211,307,401]);p.add_argument('--workers',type=int,default=2);p.add_argument('--epochs',type=int,default=2);p.add_argument('--mode',choices=['both','learn','frozen'],default='both');a=p.parse_args();jobs=[(s,m,a.assets,a.epochs) for s in a.seeds for m in ([False,True] if a.mode=='both' else [a.mode=='learn'])]
    if a.workers==1:rows=[task(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(task,jobs))
    (ROOT/'results/integration_05.json').write_text(json.dumps(dict(runs=rows,notes='Current token recognition, two prior tokens as context; training document split; frozen independent offline probes, never production.'),indent=2,allow_nan=False))
