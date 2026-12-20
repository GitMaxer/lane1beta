"""Paired NREM conductance interventions. Actual measured physiology only."""
import argparse,json,sys,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tests'))
from test_scco_integration import reduced
from run_integration_06 import MODES
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.scco.core import Edge
from ziwago.scco import AdaptiveConfig,AdaptiveMesh
from replay_integration_06 import CFG,wiring,act
from ziwago.scco.functional_credit import cold_consolidate,score
from run_credit_08 import replay,receipts

def run(seed,assets,mode,rest_ticks):
    start=time.perf_counter();torch.set_num_threads(1)
    data=json.loads((ROOT/'results/corpus_10.json').read_text());old=json.loads((ROOT/'results/corpus_05.json').read_text())
    for name in ('vocab.json','merges.txt'):assert hashlib.sha256((assets/name).read_bytes()).hexdigest()==old['audit'][name]['sha256']
    enc=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed)
    c=reduced(seed,3,64);c.learning_enabled=False;c.life.cfg.ticks_per_token=12;MODES['center_fast_gain'].apply_fresh(c)
    rng=np.random.default_rng(seed+700);records=[];t=[];sp=[];chem=[];h=[];phases=[]
    vectors={tid:F.normalize(enc.project_token_to_cortex(tid),dim=0) for rows in data['rows'].values() for r in rows for tid in r['ids']}
    def capture(out):
        for f in out.zone_event_frames:
            tick=int(f.tick_id);assert tick==len(t)+1==f.chemistry.tick_id
            t.append(tick);sp.append(f.spikes_by_zone.detach().cpu().numpy()[:,0].copy());chem.append(f.chemistry.zone_state.detach().cpu().numpy().copy());h.append(f.mesh_activity.detach().cpu().numpy()[0].copy());phases.append(c.chemistry.phase)
    def language(phase):
        for idx in rng.permutation(len(data['rows'][phase])):
            r=data['rows'][phase][idx];begin=len(t)
            for tid in r['ids']:capture(c.life.present(c,vectors[tid],plastic_override=False))
            assert len(t)-begin==36
            records.append(dict(phase=phase,idx=int(idx),target=r['target'],begin=begin,prefix_end=begin+24,end=len(t)))
    def state():
        a=c.chemistry.zone_atp.numpy();d=c.chemistry.zone_ado.numpy();return dict(tick=int(c.chemistry.tick),phase=c.chemistry.phase,atp=float(a.mean()),ado=float(d.mean()),release=float((a/(1+(d/.35)**2)).mean()),load=float(c.chemistry.zone_load.mean()))
    language('train');before=state();train_end=len(t);samples=[before];print(seed,mode,'before',before,flush=True)
    c.chemistry.request_sleep()
    c.scco_metabolic_mode=mode
    components=[]
    for i in range(rest_ticks):
        out=c.life.tick(c,torch.zeros(64));capture(out)
        cols=[c.moe_cortex.columns[j] for j in out.active_expert_ids]
        components.append([sum(float(getattr(col.pyr,k).abs().mean()) for col in cols)/3 for k in ('last_i_ff','last_i_fb','last_i_inh')]+[float(c.life.previous_load.mean()),float(c.life.previous_ca),float(c.chemistry.zone_load.mean()+c.chemistry.physiology_cfg.calcium_load_gain*c.chemistry.last_inputs['calcium_load_signal']),float(np.mean([col._mod_ctx.get('scco_basal_gain',1.) for col in cols])),float(np.mean([col._mod_ctx.get('scco_apical_gain',1.) for col in cols])),float(np.mean([col._mod_ctx.get('scco_rate_scale',1.) for col in cols])),float(sum(float(col._mod_ctx.get('scco_ca_cost',0.))*float(getattr(col.pyr,'last_scco_ca_removed',0.)) for col in cols)/3),float(sum(float(getattr(col.pyr,'last_scco_ca_removed',0.)) for col in cols)/3)])
        if (i+1)%500==0 or i+1==rest_ticks or c.chemistry.phase=='awake':samples.append(state());print(seed,mode,'rest',i+1,samples[-1],flush=True)
        if c.chemistry.phase=='awake':break
    after=state();rest_end=len(t);awake=after['phase']=='awake'
    if awake:language('test')
    t=np.array(t);sp=np.stack(sp);chem=np.stack(chem);h=np.stack(h);phases=np.array(phases)
    # Learn scout only on pre-rest frames. Frozen graph for all comparisons.
    scout=AdaptiveMesh(CFG,[e for e in wiring(3.) if e.target<52],adaptive=AdaptiveConfig(level1=11,level2=1,candidate_limit=512,selection='predictive',sketch_bins=2048,sem_release_power=.25,hierarchy=False),stream_ids=('org',),start_tick=1)
    replay(scout,sp[:train_end],chem[:train_end],t[:train_end],train_end);slots=[e.slot for e in scout.banks[0]['contacts'][0].values()];net,_=cold_consolidate(scout,slots);frames=replay(net,sp,chem,t)
    result=dict(seed=seed,mode=mode,train_end=train_end,rest_end=rest_end,ticks=len(t),before=before,after=after,samples=samples,phase_counts=dict(Counter(phases[train_end:rest_end].tolist())),transitions=c.chemistry.phase_events,rest_mean_load=float(chem[train_end:rest_end,:,2].mean()),rest_zone_spikes=int(sp[train_end:rest_end].sum()),rest_sem_events=int(frames[train_end:rest_end,52:].sum()),slots=slots,graph=scout.graph(),awake_at_boundary=awake,metrics=None)
    if awake:
        rows=receipts(frames,records,t,6);n=len(data['rows']['train']);result['metrics']={k:score(rows[:n],rows[n:],ports,6,l2=10.) for k,ports in [('base',list(range(52))),('sem',list(range(52))+slots)]};result['test_sem_events']=int(frames[rest_end:,52:].sum());result['test_base_events']=int(frames[rest_end:,:52].sum());result['test_awake_frames']=int((phases[rest_end:]=='awake').sum())
    result['component_names']=['ff','fb','inh','next_raw_load','next_ca','effective_load','basal_gain','apical_gain','target_rate_scale','next_pump_load','next_ca_removed'];result['component_means']=np.mean(components,axis=0).tolist()
    result['max_nrem_release']=float(max((float((z[:,0]/(1+(z[:,1]/.35)**2)).mean()) for z,p in zip(chem[train_end:rest_end],phases[train_end:rest_end]) if p=='nrem'),default=0))
    result['seconds']=time.perf_counter()-start
    np.savez_compressed(ROOT/'results'/f'calcium13_{seed}_{mode}.npz',metadata=np.array(json.dumps(dict(records=records,summary=result),allow_nan=False)),ticks=t,spikes=sp,zone_state=chem,host=h,frames=frames,phases=phases,components=np.asarray(components))
    return result

def task(j):return run(*j)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[2017,2111]);p.add_argument('--rest-ticks',type=int,default=4500);p.add_argument('--workers',type=int,default=4);p.add_argument('--modes',nargs='+',default=['phase','calcium','calcium_costly']);a=p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:r=list(pool.map(task,[(s,a.assets,m,a.rest_ticks) for s in a.seeds for m in a.modes]))
    (ROOT/'results/calcium_13.json').write_text(json.dumps({'runs':r},indent=2,allow_nan=False))
