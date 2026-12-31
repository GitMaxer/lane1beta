"""M270: actual new HKB observations alter live native physiology.
At first only one verified window/actor exists in detached ExperienceCore.
After 32 true native ticks, atomically publish additional recorded FIT/CAL
windows, rebuild current source-derived group field and magnitude policy;
rebind only rich input without resetting native state/time or changing Theta.
Offline exact paired replay, historical stale direction matched dose,
independent wrong-source field, zero and actual observed future teacher.
Only explicit unqualified isolated native candidate package.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .benchmark_grouped_derived_field import actual_group_packets
from .grouped_derived_field import GroupedDerivedField
from .source_magnitude_policy import SourceMagnitudePolicy
from .local_dendritic_intervention import pin
from .live_field_lease import physical_image,equal_image
from ..global_merge.experience_core import ExperienceCore
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,data,G_global):
    template,mapping,prior,target,fit,cal,held,sets,receipts,qual,reserve=data;initial_owner=template.snapshot();initial_generation=template.digest();assert len(receipts)==len(fit)+len(cal) and len(reserve)>0
    def model(owner,r):return GroupedDerivedField(owner,r,expected_generation=owner.digest(),scope=qual['scope'],context=qual['context'],predicate=qual['predicate'])
    rng=np.random.default_rng(seed+270031);P,_=np.linalg.qr(rng.normal(size=(256,47)),mode='reduced');he=[];seen=set()
    for i in rng.permutation(held):
        if G_global[i] in seen:continue
        seen.add(G_global[i]);he.append(i)
        if len(he)>=8:break
    assert len(he)>=8
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False
    columns=core.moe_cortex.columns
    for k,c in enumerate(columns):
        d=FrozenSourceAfferent(c.dendrite,torch.ones(256,dtype=c.dendrite.w_syn.dtype),seed=seed+270131+k,gain=2.);d.set_rich(torch.zeros_like(d.rich),absent=True);c.dendrite=d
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
    def install(direction,gain):
        field=direction@P.T;img=[physical_image(c.dendrite) for c in columns];clock=int(core.chemistry.tick)
        for c in columns:
            x=torch.as_tensor(field,dtype=c.dendrite.rich.dtype,device=c.dendrite.rich.device);c.dendrite.set_rich(x,absent=float(torch.linalg.vector_norm(x))<=1e-12);c.dendrite.gain=max(1e-8,float(gain))
        assert all(equal_image(a,physical_image(c.dendrite)) for a,c in zip(img,columns));assert fixed==[pin(c.dendrite.w_syn) for c in columns] and int(core.chemistry.tick)==clock
    def collect(n,policy=None,owner=None,prior_q=None,frame=None):
        nonlocal ticks
        sp=[];me=[];vol=[];dose=0.
        for _ in range(n):
            if policy is not None:
                z=policy.read(owner,prior_q,expected_generation=frame.generation);assert z.policy_pin==frame.policy_pin and z.gain==frame.gain;np.testing.assert_array_equal(z.direction,frame.direction)
            q=core._single_tick_cortical_step(cue,hippocampal_learning_override=False)
            sp.append(q.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());me.append(q.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());vol.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]));f=q.zone_event_frames[0].zone_afferents[:,0].detach().float().cpu().numpy()
            for k,c in enumerate(columns):dose+=(c.dendrite.gain*float(np.linalg.norm(f[k])))**2*float(c.dendrite.rich.square().sum())
        ticks+=n;assert fixed==[pin(c.dendrite.w_syn) for c in columns];return tuple(np.stack(t) for t in (sp,me,vol)),dose
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    def unit(v):n=np.linalg.norm(v);return v/n if n>1e-12 else np.zeros_like(v)
    results=[]
    try:
        for j,i in enumerate(he[:4]):
            owner=ExperienceCore.restore(initial_owner);assert owner.digest()==initial_generation;m1=model(owner,tuple(receipts));p1=SourceMagnitudePolicy(owner,m1,expected_generation=owner.digest());old=p1.read(owner,prior[i],expected_generation=owner.digest());restore();install(old.direction,old.gain);prefix,_=collect(32,p1,owner,prior[i],old);tick_before=int(core.chemistry.tick)
            # External real packet acquisition on current detached authority,
            # with no native step/reset while source publication/model build.
            new_receipts=tuple(x.receipt for x in owner.revise(tuple(b for _,b in reserve),expected_digest=owner.digest()));assert len(new_receipts)==len(reserve)
            refused=0
            try:p1.read(owner,prior[i],expected_generation=owner.digest())
            except ValueError:refused+=1
            else:raise AssertionError('stale magnitude policy accepted')
            m4=model(owner,tuple(receipts)+new_receipts);p4=SourceMagnitudePolicy(owner,m4,expected_generation=owner.digest());now=p4.read(owner,prior[i],expected_generation=owner.digest());assert int(core.chemistry.tick)==tick_before and m1.fit_groups==m4.fit_groups
            install(now.direction,now.gain);actual,dose_actual=collect(32,p4,owner,prior[i],now)
            # Historical controls run only on restored isolated native states.
            # They are not current source authority reads after publication.
            t=target[i]-prior[i];true_gain=p4.cap*min(float(np.linalg.norm(t))/p4.bound,1.);bad=p4.read(owner,prior[he[4+j]],expected_generation=owner.digest())
            fields={'actual_replay':(now.direction,now.gain),'stale':(old.direction,old.gain),'stale_matched':(old.direction,now.gain),'source_mispaired':(bad.direction,now.gain),'zero':(np.zeros(47),0.),'teacher':(unit(t),true_gain)};out={};dose={}
            for k,(d,g) in fields.items():
                restore();install(old.direction,old.gain);before,_=collect(32);assert same(prefix,before);install(d,g);out[k],dose[k]=collect(32)
            assert same(actual,out['actual_replay']) and dose_actual==dose['actual_replay'];teacher=out['teacher'];null=out['zero'];out['actual']=actual;dose['actual']=dose_actual
            metric={k:dict(branch_mse=float(np.mean((v[2]-teacher[2])**2)),mesh_mse=float(np.mean((v[1]-teacher[1])**2)),spike_hamming=float(np.mean(v[0]!=teacher[0])),dose=dose[k],spike_difference=not np.array_equal(v[0],null[0])) for k,v in out.items() if k not in ('teacher','actual_replay')}
            results.append(dict(exact_prefix=True,exact_live_replay=True,source_refusal=refused,initial_fit_rows=m1.fit_rows,current_fit_rows=m4.fit_rows,fit_groups=m4.fit_groups,initial_sources=len(receipts),new_sources=len(new_receipts),current_rank=m4.rank,source_generation_changed=owner.digest()!=initial_generation,field_l2=float(np.linalg.norm(now.direction*now.norm-old.direction*old.norm)),old_gain=old.gain,current_gain=now.gain,teacher_active=not np.array_equal(teacher[0],null[0]),changed_spikes=not np.array_equal(actual[0],out['stale'][0]),changed_mesh=not np.array_equal(actual[1],out['stale'][1]),numeric_mse=dict(old=float(np.mean((old.direction*old.norm-t)**2)),new=float(np.mean((now.direction*now.norm-t)**2)),zero=float(np.mean(t**2))),metrics=metric));print(seed,j+1,results[-1],flush=True)
        assert template.digest()==initial_generation
        return dict(seed=seed,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm,case_results=results,rollback_exact=True,fit_groups=len(fit),cal_groups=len(cal),source_initial_unchanged=True)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1)
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);seeds=(270101,270111,270121);results=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in seeds:
        if any(z['seed']==seed for z in results):continue
        data=actual_group_packets(seed,rs,X,Y,B,G,C,staged=True);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:result=run(core,seed,data,G);results.append(result)
        finally:core.close()
        report=dict(scope='live actual staged additional HKB observations, source current immutable model and magnitude rebind without native reset, exact historical replay and matched source/teacher controls; no language or energy claim',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=results,complete=len(results)==len(seeds));t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
