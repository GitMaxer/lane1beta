"""M265: native impact of source-group balanced knowledge acquisition.
Same actor budget, one vs four actual HKB packet windows per actor. Actual
candidate M is a predicted residual; both use fixed FIT physical scale and
same cue/Theta/prefix, compared to observed future teacher and matched norm
single/wrong actor/zero. No output readout or language claim.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .benchmark_grouped_derived_field import actual_group_packets
from .derived_experience_field import signed
from .grouped_derived_field import GroupedDerivedField
from .local_dendritic_intervention import pin
from .live_field_lease import physical_image,equal_image
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,data,G_global):
    owner,mapping,prior,target,fit,cal,held,sets,receipts,qual=data
    r1=tuple(mapping[i] for a in fit+cal for i in a[:1]);r4=tuple(mapping[i] for a in fit+cal for i in a[:4]);m1=GroupedDerivedField(owner,r1,**qual);m=GroupedDerivedField(owner,r4,**qual)
    def predict(i,model=m):return model.predict(owner,prior[i],expected_generation=owner.digest())
    _,body=owner.views();fitnorm=[]
    for receipt in r4:
        o=body._active[receipt[0]][1]
        if o.partition=='fit':fitnorm.append(float(np.linalg.norm(signed(o.after)-signed(o.before))))
    bound=max(float(np.quantile(fitnorm,.9)),1e-8)
    rng=np.random.default_rng(seed+265031);P,_=np.linalg.qr(rng.normal(size=(256,47)),mode='reduced')
    # One held window per independent group, selected by prior-only stable
    # order, not sign, error, actual physical teacher, or native outcomes.
    he=[];seen=set()
    for i in rng.permutation(held):
        if G_global[i] in seen:continue
        seen.add(G_global[i]);he.append(i)
        if len(he)>=8:break
    assert len(he)>=8
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False
    columns=core.moe_cortex.columns
    # Fixed synapse distribution; rich vector lives in 256D. No output edits.
    for k,c in enumerate(columns):
        d=FrozenSourceAfferent(c.dendrite,torch.ones(256,dtype=c.dendrite.w_syn.dtype),seed=seed+265131+k,gain=2.);d.set_rich(torch.zeros_like(d.rich),absent=True);c.dendrite=d
    owners=[c.dendrite for c in columns];cue=core.compute_stimulus_vec64(core.encode_text('What happens next?')).detach().clone();warm=0.
    for q in ('standing','turn slowly','turn around','move forward','stay still','walking','step to the side','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(q))
        for _ in range(8):warm+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    fixed=[pin(c.dendrite.w_syn) for c in columns];ticks=0
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    root=digest();snap=core.export_runtime_state();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
    def restore():
        for c,d in zip(columns,owners):c.dendrite=d
        core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert root==digest();core.moe_cortex.capture_zone_afferents=True
    def install(field,factor=1.,fixed_gain=False):
        norm=float(np.linalg.norm(field));field=field@P.T;img=[physical_image(c.dendrite) for c in columns]
        for c in columns:
            x=torch.as_tensor(field,dtype=c.dendrite.rich.dtype,device=c.dendrite.rich.device);c.dendrite.set_rich(x,absent=float(torch.linalg.vector_norm(x))<=1e-12);c.dendrite.gain=max(1e-8,2.*factor*(1. if fixed_gain else min(norm/bound,1.)))
        assert all(equal_image(a,physical_image(c.dendrite)) for a,c in zip(img,columns));assert fixed==[pin(c.dendrite.w_syn) for c in columns]
    def collect(n):
        nonlocal ticks
        sp=[];me=[];vol=[];dose=0.
        for _ in range(n):
            q=core._single_tick_cortical_step(cue,hippocampal_learning_override=False)
            sp.append(q.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());me.append(q.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());vol.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]));f=q.zone_event_frames[0].zone_afferents[:,0].detach().float().cpu().numpy()
            for k,c in enumerate(columns):dose+=(c.dendrite.gain*float(np.linalg.norm(f[k])))**2*float(c.dendrite.rich.square().sum())
        ticks+=n;assert fixed==[pin(c.dendrite.w_syn) for c in columns];return tuple(np.stack(t) for t in (sp,me,vol)),dose
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    restore();prefix,_=collect(16);null,dose0=collect(32);cases=[]
    try:
        for j,i in enumerate(he[:4]):
            p=predict(i);d=p-prior[i];one=predict(i,m1)-prior[i];t=target[i]-prior[i];other=he[4+j];bad=predict(other)-prior[other];norm=float(np.linalg.norm(d))
            def match(x):return x*norm/max(np.linalg.norm(x),1e-12)
            fields={'scaled':(d,1.,False),'single':(one,1.,False),'single_matched':(match(one),1.,False),'source_mispaired':(match(bad),1.,False),'teacher':(t,1.,False)};out={};dose={}
            for k,(z,factor,fixed_gain) in fields.items():restore();pre,_=collect(16);assert same(pre,prefix);install(z,factor,fixed_gain);out[k],dose[k]=collect(32)
            restore();pre,_=collect(16);assert same(pre,prefix);install(d);ref,ref_d=collect(32);assert same(ref,out['scaled']) and ref_d==dose['scaled'];teacher=out['teacher'];out['zero']=null;dose['zero']=dose0
            metrics={k:dict(branch_mse=float(np.mean((v[2]-teacher[2])**2)),mesh_mse=float(np.mean((v[1]-teacher[1])**2)),spike_hamming=float(np.mean(v[0]!=teacher[0])),dose=dose[k],spike_difference=not np.array_equal(v[0],null[0])) for k,v in out.items() if k!='teacher'}
            cases.append(dict(teacher_active=not np.array_equal(teacher[0],null[0]),numeric_mse=dict(scaled=float(np.mean((d-t)**2)),single=float(np.mean((one-t)**2)),zero=float(np.mean(t**2))),predicted_norm=norm,teacher_norm=float(np.linalg.norm(t)),metrics=metrics,exact_reference=True));print(seed,j+1,cases[-1],flush=True)
        return dict(seed=seed,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm,case_results=cases,rollback_exact=True,source_receipts=len(receipts),single_rank=m1.rank,multi_rank=m.rank,single_fit_rows=m1.fit_rows,multi_fit_rows=m.fit_rows,fit_source_groups=m.fit_groups,fit_norm_bound=bound)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1)
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);seeds=(265101,265111,265121);results=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in seeds:
        if any(z['seed']==seed for z in results):continue
        data=actual_group_packets(seed,rs,X,Y,B,G,C);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:result=run(core,seed,data,G);results.append(result)
        finally:core.close()
        report=dict(scope='actual source HKB grouped 1 vs 4 packet windows per actor with same group budget, actual physical residual amplitude-coded, same cue/Theta/teacher, single direction norm matched, wrong actor matched, zero',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=results,complete=len(results)==len(seeds));t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
