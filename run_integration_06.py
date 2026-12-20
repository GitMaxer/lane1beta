"""I-06 matched-state causal diagnostic; no online language substitution."""
import argparse,json,sys,time,hashlib
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tests'))
from test_scco_integration import reduced,differences
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core.neuron import USNeuronPool
from ziwago.core.dendrite import DendriticTree
from ziwago.thalamus.relay import ThalamusFO
from ziwago.cortex.column import CorticalColumn
from ziwago.scco.sensory_probe import SensoryCalibration
from ziwago.scco.core import Config,Edge
from ziwago.scco.shadow_bridge import ShadowMesh,local_actuation_from_host
from ziwago.scco.language_probe import TemporalProbe,fit_linear,metrics

MODES={'legacy':SensoryCalibration(),'centered':SensoryCalibration(True),'fast':SensoryCalibration(False,2.),'center_fast':SensoryCalibration(True,2.),'center_fast_gain':SensoryCalibration(True,2.,4.)}

@contextmanager
def instrument(core,rows):
    """Local, synchronous instrumentation; no tensor or host write."""
    fo,co,de,ne=ThalamusFO.step,CorticalColumn.step,DendriticTree.step,USNeuronPool.step
    active=[None]
    def arr(x):return x.detach().cpu().numpy().reshape(-1).copy()
    def fo_step(self,*a,**kw):
        out=fo(self,*a,**kw); rows.append({'fo':arr(out),'columns':{}});return out
    def col_step(self,*a,**kw):
        ix=next(i for i,c in enumerate(core.moe_cortex.columns) if c is self)
        d={'relay':arr(kw['x_ff'] if 'x_ff' in kw else a[0])};rows[-1]['columns'][ix]=d;active[0]=d
        try:return co(self,*a,**kw)
        finally:active[0]=None
    def dend_step(self,*a,**kw):
        out=de(self,*a,**kw)
        if active[0] is not None:active[0]['tree']=arr(out)
        return out
    def neuron_step(self,*a,**kw):
        out=ne(self,*a,**kw)
        if active[0] is not None:
            active[0].update(ampa=arr(a[0]),current=arr(self.last_i_ff),basal=arr(out.v_d),soma=arr(out.v_s_pre_reset),margin=arr(out.v_s_pre_reset-out.theta_eff),spikes=arr(out.s))
        return out
    with patch.object(ThalamusFO,'step',fo_step),patch.object(CorticalColumn,'step',col_step),patch.object(DendriticTree,'step',dend_step),patch.object(USNeuronPool,'step',neuron_step):yield

def run(seed,assets,mode,contexts_n=6,dwell=4,full=False,offset=0):
    torch.set_num_threads(1);start=time.perf_counter()
    data=json.loads((ROOT/'results/corpus_05.json').read_text());ids=data['target_ids']
    for name in ('vocab.json','merges.txt'):
        assert hashlib.sha256((assets/name).read_bytes()).hexdigest()==data['audit'][name]['sha256']
    enc=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed)
    contexts={};seen=set()
    for phase in ('train','test'):
        contexts[phase]=[]
        for r in data['rows'][phase]:
            x=tuple(r['ids'][:2])
            if x in seen:continue
            seen.add(x);contexts[phase].append(x)
            if len(contexts[phase])==contexts_n+offset:break
        contexts[phase]=contexts[phase][offset:]
        assert len(contexts[phase])==contexts_n
    vectors={tid:F.normalize(enc.project_token_to_cortex(tid),dim=0) for tid in set(ids+[i for rs in contexts.values() for r in rs for i in r])}
    c=reduced(seed,3,64);c.learning_enabled=False; c.life.cfg.ticks_per_token=dwell
    MODES[mode].apply_fresh(c);initial=c.export_runtime_state();records=[];rollback=0;physical=0
    rows=[]
    def present(tid):
        nonlocal physical
        rows.clear()
        with instrument(c,rows):out=c.life.present(c,vectors[tid],plastic_override=False)
        physical+=len(out.zone_event_frames);assert len(rows)==len(out.zone_event_frames)==dwell
        result=[]
        for f,diag in zip(out.zone_event_frames,rows):
            stages={'fo':diag['fo'],'relay':next(iter(diag['columns'].values()))['relay'],'route':np.array([i in diag['columns'] for i in range(3)],dtype=np.float32)}
            for k in ('tree','ampa','current','basal','soma','margin','spikes'):
                stages[k]=np.concatenate([diag['columns'][i][k] if i in diag['columns'] else np.zeros(64,np.float32) for i in range(3)])
            sp=f.spikes_by_zone.detach().cpu().numpy()[:,0].copy()
            assert np.array_equal(stages['spikes'],sp.reshape(-1))
            result.append((int(f.tick_id),sp,f.chemistry.zone_state.detach().cpu().numpy().copy(),f.mesh_activity.detach().cpu().numpy()[0].copy(),stages))
        return result
    for phase,rs in contexts.items():
        for i,ctx in enumerate(rs):
            c.load_runtime_state(initial,remove_missing_attributes=True)
            pref=present(ctx[0])+present(ctx[1]);branch=c.export_runtime_state()
            for y,tid in enumerate(ids):
                c.load_runtime_state(branch,remove_missing_attributes=True)
                assert not differences(branch,c.export_runtime_state()), differences(branch,c.export_runtime_state());rollback+=1
                tail=present(tid);f={key:np.stack([r[4][key] for r in tail]) for key in tail[0][4]};f['host']=np.stack([r[3] for r in tail]);f['vsa']=vectors[tid].numpy()[None,:];f['full_spikes']=np.stack([r[1] for r in pref+tail]);f['full_zone_state']=np.stack([r[2] for r in pref+tail]);f['full_ticks']=np.array([r[0] for r in pref+tail])
                for name,w in [('fixed',1.35),('gain3',3.)]:
                    m=ShadowMesh(Config(zones=3,sources_per_zone=64,populations=64),[Edge(z*64+j,j,w) for z in range(3) for j in range(64)],stream_ids=('org',),start_tick=1)
                    stream=[m.step(sp[:,None,:],local_actuation_from_host(SimpleNamespace(tick_id=t,zone_state=zs)),stream_ids=('org',)).activity[0] for t,sp,zs,_,_ in pref+tail];f[name]=np.stack(stream[-dwell:])
                records.append(dict(phase=phase,context=i,target=y,ticks=np.array([r[0] for r in tail]),**f))
    tr=[i for i,r in enumerate(records) if r['phase']=='train'];te=[i for i,r in enumerate(records) if r['phase']=='test'];y=[r['target'] for r in records];yt=[y[i] for i in tr];ye=[y[i] for i in te];results={}
    for mode_name in ('vsa','fo','relay','route','tree','ampa','current','basal','soma','margin','spikes','host','fixed','gain3'):
        f=np.stack([r[mode_name] for r in records]); x=torch.from_numpy(f.reshape(len(f),-1).astype(np.float32));mu=x[tr].mean(0);sd=x[tr].std(0,unbiased=False).clamp_min(1e-4);x=((x-mu)/sd).clamp(-12,12);w=fit_linear(x[tr],yt,len(ids));res=dict(train=metrics(x[tr]@w,yt),test=metrics(x[te]@w,ye))
        groups=[f[[k for k in te if records[k]['context']==j]] for j in range(contexts_n)]
        res['test'].update(distinct=[len({a.tobytes() for a in g}) for g in groups],mean_pair_rms=float(np.mean([np.sqrt(np.mean((g[i]-g[j])**2)) for g in groups for i in range(len(ids)) for j in range(i)])),active_frames=int(np.any(f[te]!=0,axis=-1).sum()),mean=float(f[te].mean()))
        if mode_name in ('spikes','host','fixed','gain3'):
            probe=TemporalProbe(f.shape[-1],ids,seed=seed+19);v=torch.stack([probe.features(r[mode_name],r['ticks'],binary=mode_name!='host') for r in records]);w2=fit_linear(v[tr],yt,len(ids));res['temporal_test']=metrics(v[te]@w2,ye)
        results[mode_name]=res
    out=dict(seed=seed,mode=mode,dwell=dwell,contexts=contexts_n,context_offset=offset,physical_ticks=physical,rollbacks=rollback,results=results,seconds=time.perf_counter()-start)
    print('I06',seed,mode,dwell,{k:(round(v['test']['accuracy'],3),round(np.mean(v['test']['distinct']),1)) for k,v in results.items()},flush=True)
    if full:np.savez_compressed(ROOT/'results'/f'i06_{seed}_{mode}_{dwell}.npz',metadata=np.array(json.dumps(dict(contexts=contexts,ids=ids,rows=[{k:r[k] for k in ('phase','context','target')} for r in records]),allow_nan=False)),ticks=np.stack([r['ticks'] for r in records]),**{k:np.stack([r[k] for r in records]) for k in tuple(results)+('full_spikes','full_zone_state','full_ticks')})
    return out

def task(args):return run(*args)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[211]);p.add_argument('--modes',nargs='+',choices=list(MODES),default=list(MODES));p.add_argument('--contexts',type=int,default=6);p.add_argument('--offset',type=int,default=0);p.add_argument('--dwell',type=int,nargs='+',default=[4]);p.add_argument('--workers',type=int,default=2);p.add_argument('--output',default='pilot_06.json');p.add_argument('--full',action='store_true');a=p.parse_args();jobs=[(s,a.assets,m,a.contexts,d,a.full,a.offset) for s in a.seeds for m in a.modes for d in a.dwell]
    if a.workers==1:out=[task(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:out=list(pool.map(task,jobs))
    (ROOT/'results'/a.output).write_text(json.dumps({'runs':out},indent=2,allow_nan=False))
