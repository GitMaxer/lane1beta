"""M289: source-derived temporal innovation instead of cumulative correction.
Same physical teacher uses actual successive state changes. Recursively
predicted step-to-step innovations, matched cumulative state difference,
direct horizon innovations, wrong actor/order with matched norm; continuous
native segments, no decoder hook or factual admission.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .benchmark_kit_motion_caption import rows
from .benchmark_grouped_temporal_composition import sequences,temporal_models
from .temporal_forecast_lease import TemporalForecastLease
from .source_magnitude_policy import SourceMagnitudePolicy
from .local_dendritic_intervention import pin
from .live_field_lease import physical_image,equal_image
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,seq,data):
    owner,models,by_pred,preds,z,q,w,sets,fi,ca,he,receipts=data;generation=owner.digest();model=models[preds[0]];lease=TemporalForecastLease(owner,model,expected_generation=generation);scale=SourceMagnitudePolicy(owner,model,expected_generation=generation);rng=np.random.default_rng(seed+289031);P,_=np.linalg.qr(rng.normal(size=(256,47)),mode='reduced');ids=[];seen=set()
    for i in rng.permutation(len(he)):
        g=seq[he[i]]['group']
        if g in seen:continue
        seen.add(g);ids.append(i)
        if len(ids)>=8:break
    assert len(ids)>=8
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False
    columns=core.moe_cortex.columns
    for k,c in enumerate(columns):
        d=FrozenSourceAfferent(c.dendrite,torch.ones(256,dtype=c.dendrite.w_syn.dtype),seed=seed+289131+k,gain=2.);d.set_rich(torch.zeros_like(d.rich),absent=True);c.dendrite=d
    owners=[c.dendrite for c in columns];cue=core.compute_stimulus_vec64(core.encode_text('What happens next?')).detach().clone();warm=0.
    for text in ('standing','turn slowly','turn around','move forward','stay still','walking','step to the side','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(text))
        for _ in range(8):warm+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    fixed=[pin(c.dendrite.w_syn) for c in columns];ticks=0
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    root=digest();snap=core.export_runtime_state();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
    def restore():
        for c,d in zip(columns,owners):c.dendrite=d
        core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert root==digest();core.moe_cortex.capture_zone_afferents=True
    def install(field):
        norm=float(np.linalg.norm(field));f=field@P.T;img=[physical_image(c.dendrite) for c in columns];clock=int(core.chemistry.tick)
        for c in columns:
            x=torch.as_tensor(f,dtype=c.dendrite.rich.dtype,device=c.dendrite.rich.device);c.dendrite.set_rich(x,absent=norm<=1e-12);c.dendrite.gain=max(1e-8,scale.cap*min(norm/scale.bound,1.))
        assert all(equal_image(a,physical_image(c.dendrite)) for a,c in zip(img,columns));assert fixed==[pin(c.dendrite.w_syn) for c in columns] and int(core.chemistry.tick)==clock
    def collect(n):
        nonlocal ticks
        sp=[];me=[];vol=[];dose=0.
        for _ in range(n):
            v=core._single_tick_cortical_step(cue,hippocampal_learning_override=False);sp.append(v.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());me.append(v.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());vol.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]));f=v.zone_event_frames[0].zone_afferents[:,0].detach().float().cpu().numpy()
            for k,c in enumerate(columns):dose+=(c.dendrite.gain*float(np.linalg.norm(f[k])))**2*float(c.dendrite.rich.square().sum())
        ticks+=n;assert fixed==[pin(c.dendrite.w_syn) for c in columns];return tuple(np.stack(t) for t in (sp,me,vol)),dose
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    def metrics(v,t):return dict(branch_mse=float(np.mean((v[2]-t[2])**2)),mesh_mse=float(np.mean((v[1]-t[1])**2)),spike_hamming=float(np.mean(v[0]!=t[0])))
    restore();prefix,_=collect(16);cases=[]
    try:
        for j,i in enumerate(ids[:4]):
            f=lease.read(owner,q[i],expected_generation=generation,horizon=3);assert lease.verify(owner,q[i],f,expected_generation=generation);states=np.stack([a.state for a in f.steps]);actual=np.diff(np.vstack([q[i],states]),axis=0);cumulative=states-q[i];true=np.diff(z[i],axis=0);direct_states=np.stack([models[k].predict(owner,q[i],expected_generation=generation) for k in preds]);direct=np.diff(np.vstack([q[i],direct_states]),axis=0);other=ids[j+4];badf=lease.read(owner,q[other],expected_generation=generation,horizon=3);bad=np.diff(np.vstack([q[other],np.stack([v.state for v in badf.steps])]),axis=0);norm=np.linalg.norm(actual,axis=1,keepdims=True)
            def match(x):return x*norm/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
            fields={'recursive':actual,'direct':direct,'direct_matched':match(direct),'cumulative_matched':match(cumulative),'wrong_actor':match(bad),'wrong_order':match(actual[::-1]),'zero':np.zeros_like(actual),'teacher':true};out={};dose={}
            for k,trajectory in fields.items():
                restore();base,_=collect(16);assert same(base,prefix);parts=[];dd=[]
                for h,v in enumerate(trajectory):
                    if k=='recursive':assert lease.verify(owner,q[i],f,expected_generation=generation)
                    install(v);part,dos=collect(16);parts.append(part);dd.append(dos)
                out[k]=parts;dose[k]=dd
            restore();base,_=collect(16);assert same(base,prefix);replay=[]
            for v in actual:install(v);part,_=collect(16);replay.append(part)
            assert all(same(a,b) for a,b in zip(replay,out['recursive']));metric={}
            for k,a in out.items():
                if k=='teacher':continue
                metric[k]=[dict(**metrics(v,t),dose=dose[k][h],spike_difference_from_zero=not np.array_equal(v[0],out['zero'][h][0])) for h,(v,t) in enumerate(zip(a,out['teacher']))]
            cases.append(dict(exact_reference=True,forecast_steps=3,numeric=dict(recursive=[float(np.mean((a-b)**2)) for a,b in zip(actual,true)],direct=[float(np.mean((a-b)**2)) for a,b in zip(direct,true)],cumulative_matched=[float(np.mean((a-b)**2)) for a,b in zip(match(cumulative),true)],zero=[float(np.mean(b*b)) for b in true]),teacher_active=[not np.array_equal(a[0],b[0]) for a,b in zip(out['teacher'],out['zero'])],metrics=metric));print(seed,j+1,cases[-1],flush=True)
        return dict(seed=seed,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm,case_results=cases,rollback_exact=True,source_receipts=len(receipts),magnitude_bound=scale.bound,held_actor_cases=len(cases),source_generation_unchanged=owner.digest()==generation)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1);rs,manifest=rows(a.assets,a.limit);seq=sequences(rs);seeds=(289101,289111,289121);results=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in seeds:
        if any(z['seed']==seed for z in results):continue
        data=temporal_models(seed,seq);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:result=run(core,seed,seq,data);results.append(result)
        finally:core.close()
        report=dict(scope='actual HKB recursive temporal innovations vs same-dose cumulative/directed/wrong/order/zero, teacher successive changes, continuous native physiological horizon sequence, no language claim',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_sequences=len(seq),panels=results,complete=len(results)==len(seeds));t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
