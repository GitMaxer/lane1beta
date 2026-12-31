"""M301 branch-local physiological trace probe on actual ordered source fields.
Fixed base synapses and ordinary 64D cue, same-final-C and 32 no-rich ticks.
During encoding/delay observe real local voltages only. At a fixed four-tick
pulse, read bounded transient stock conductance from the accumulated trace,
compare no modulation, permuted trace, and reset trace. No output or Mesh
injection, no teacher labels in trace, exact replay from pre-probe boundary.
This explicit research wrapper is not installed in the native package.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .benchmark_kit_motion_caption import rows
from .benchmark_grouped_temporal_composition import sequences,temporal_models
from .temporal_forecast_lease import TemporalForecastLease
from .source_magnitude_policy import SourceMagnitudePolicy
from .physiological_facilitation import BranchTrace
from .local_dendritic_intervention import pin
from .live_field_lease import physical_image,equal_image
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,seq,data):
    owner,models,by_pred,preds,z,q,w,sets,fi,ca,he,receipts=data;generation=owner.digest();model=models[preds[0]];lease=TemporalForecastLease(owner,model,expected_generation=generation);scale=SourceMagnitudePolicy(owner,model,expected_generation=generation);rng=np.random.default_rng(seed+301031);P,_=np.linalg.qr(rng.normal(size=(256,47)),mode='reduced');ids=[];seen=set()
    for i in rng.permutation(len(he)):
        g=seq[he[i]]['group']
        if g in seen:continue
        seen.add(g);ids.append(i)
        if len(ids)>=8:break
    assert len(ids)>=8
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.dialogue_writes_enabled=False
    columns=core.moe_cortex.columns
    for k,c in enumerate(columns):
        d=FrozenSourceAfferent(c.dendrite,torch.ones(256,dtype=c.dendrite.w_syn.dtype),seed=seed+301131+k,gain=2.);d.set_rich(torch.zeros_like(d.rich),absent=True);c.dendrite=d
    owners=[c.dendrite for c in columns];traces=[BranchTrace(d,tau=64.,gain=.5) for d in owners];perms=[torch.roll(torch.arange(d.k,device=d.w_syn.device),1) for d in owners];cue=core.compute_stimulus_vec64(core.encode_text('What happens next?')).detach().clone();warm=0.
    pulse=core.compute_stimulus_vec64(core.encode_text('Observe the situation.')).detach().clone();pulse=pulse*(torch.linalg.vector_norm(cue)/torch.linalg.vector_norm(pulse));assert not torch.equal(pulse,cue)
    for text in ('standing','turn slowly','turn around','move forward','stay still','walking','step to the side','stand upright'):
        x=core.compute_stimulus_vec64(core.encode_text(text))
        for _ in range(8):warm+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    fixed=[pin(c.dendrite.w_syn) for c in columns];ticks=0
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    root=digest();snap=core.export_runtime_state();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
    def restore():
        for c,d in zip(columns,owners):c.dendrite=d
        core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert root==digest();core.moe_cortex.capture_zone_afferents=True
        for trace in traces:trace.reset()
    def install(field):
        norm=float(np.linalg.norm(field));f=field@P.T;img=[physical_image(c.dendrite) for c in columns];clock=int(core.chemistry.tick)
        for c in columns:
            x=torch.as_tensor(f,dtype=c.dendrite.rich.dtype,device=c.dendrite.rich.device);c.dendrite.set_rich(x,absent=norm<=1e-12);c.dendrite.gain=max(1e-8,scale.cap*min(norm/scale.bound,1.))
        assert all(equal_image(a,physical_image(c.dendrite)) for a,c in zip(img,columns));assert fixed==[pin(c.dendrite.w_syn) for c in columns] and int(core.chemistry.tick)==clock
    def collect(n,stim=None,mode='none'):
        nonlocal ticks
        sp=[];me=[];vol=[];dose=0.
        for _ in range(n):
            before=[d.branch_v.detach().clone() for d in owners];base=[d.w_syn for d in owners]
            if mode in ('local','permute','reset'):
                for d,tr,perm in zip(owners,traces,perms):d.w_syn=tr.conductance(d,permutation=perm if mode=='permute' else None)
            try:v=core._single_tick_cortical_step(cue if stim is None else stim,hippocampal_learning_override=False)
            finally:
                for d,W in zip(owners,base):d.w_syn=W
            for d,tr,pv in zip(owners,traces,before):tr.observe(d,pv,d.branch_v)
            sp.append(v.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());me.append(v.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());vol.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]));f=v.zone_event_frames[0].zone_afferents[:,0].detach().float().cpu().numpy()
            for k,c in enumerate(columns):dose+=(c.dendrite.gain*float(np.linalg.norm(f[k])))**2*float(c.dendrite.rich.square().sum())
        ticks+=n;assert fixed==[pin(c.dendrite.w_syn) for c in columns];return tuple(np.stack(t) for t in (sp,me,vol)),dose
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    def metrics(v,t):return dict(branch_mse=float(np.mean((v[2]-t[2])**2)),mesh_mse=float(np.mean((v[1]-t[1])**2)),spike_hamming=float(np.mean(v[0]!=t[0])))
    restore();prefix,_=collect(16);cases=[]
    def equal_ab(x):
        x=x.copy();norm=np.linalg.norm(x[:2],axis=1);target=float(np.sqrt(np.mean(norm**2)))
        if np.min(norm)<=1e-12:return None
        x[:2]*=target/norm[:,None];return x
    def compare(v,t):return metrics(v,t)
    def cat(parts):return tuple(np.concatenate([p[j] for p in parts],axis=0) for j in range(3))
    try:
        for j,i in enumerate(ids[:3]):
            f=lease.read(owner,q[i],expected_generation=generation,horizon=3);assert lease.verify(owner,q[i],f,expected_generation=generation);actual=equal_ab(np.diff(np.vstack([q[i],np.stack([a.state for a in f.steps])]),axis=0));true=equal_ab(np.diff(z[i],axis=0));other=ids[j+4];badf=lease.read(owner,q[other],expected_generation=generation,horizon=3);bad=np.diff(np.vstack([q[other],np.stack([v.state for v in badf.steps])]),axis=0)
            if actual is None or true is None:cases.append(dict(qualified=False,reason='zero A/B innovation'));continue
            norm=np.linalg.norm(actual,axis=1,keepdims=True);bad=bad*norm/np.maximum(np.linalg.norm(bad,axis=1,keepdims=True),1e-12);order=np.array([1,0,2]);fields={'actual_ab':actual,'actual_ba':actual[order],'teacher_ab':true,'teacher_ba':true[order],'wrong_ab':bad,'wrong_ba':bad[order]};out={};dose={}
            # Shared encoding + delay, then replay from exact physical and
            # explicitly owned transient-trace boundary for each intervention.
            norms={}
            for k,trajectory in fields.items():
                out[k]={};dose[k]={}
                restore();base,_=collect(16);assert same(base,prefix);dd=[]
                for v in trajectory:install(v);part,dos=collect(16);dd.append(dos)
                install(np.zeros(47));delay,dt=collect(32);boundary=core.export_runtime_state();bd=digest();states=[t.state.clone() for t in traces];brt=torch.random.get_rng_state();brn=np.random.get_state();brr=random.getstate();norms[k]=[float(t.norm()) for t in states]
                def boundary_restore():
                    for c,d in zip(columns,owners):c.dendrite=d
                    core.load_runtime_state(boundary,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(brt);np.random.set_state(brn);random.setstate(brr);assert digest()==bd
                    for t,z1 in zip(traces,states):t.state=z1.clone()
                for mode in ('none','local','permute','reset'):
                    boundary_restore()
                    if mode=='reset':
                        for tr in traces:tr.reset()
                    probe,dp=collect(4,pulse,mode=mode);tail,df=collect(12);out[k][mode]=dict(delay=delay,probe=probe,tail=tail,both=cat([probe,tail]));dose[k][mode]=dd+[dt,dp,df]
                if k=='actual_ab':
                    boundary_restore();probe,_=collect(4,pulse,mode='local');tail,_=collect(12);assert same(probe,out[k]['local']['probe']) and same(tail,out[k]['local']['tail'])
            report={}
            for mode in ('none','local','permute','reset'):
                report[mode]={}
                for region in ('delay','probe','tail','both'):
                    t1,t2=out['teacher_ab'][mode][region],out['teacher_ba'][mode][region];a1,a2=out['actual_ab'][mode][region],out['actual_ba'][mode][region];d1,d2=out['wrong_ab'][mode][region],out['wrong_ba'][mode][region];m1=compare(a1,t1);m2=compare(a2,t2);x1=compare(a1,t2);x2=compare(a2,t1);tsep=compare(t1,t2);report[mode][region]=dict(teacher_order_difference=tsep,teacher_spike_distinct=not np.array_equal(t1[0],t2[0]),actual_order_difference=compare(a1,a2),actual_spike_distinct=not np.array_equal(a1[0],a2[0]),actual_ab_own=m1,actual_ba_own=m2,actual_ab_opposite=x1,actual_ba_opposite=x2,own_branch_both=bool(m1['branch_mse']<x1['branch_mse']-1e-12 and m2['branch_mse']<x2['branch_mse']-1e-12),own_spike_both=bool(m1['spike_hamming']<x1['spike_hamming'] and m2['spike_hamming']<x2['spike_hamming']),wrong_ab_own=compare(d1,t1),wrong_ba_own=compare(d2,t2))
            cases.append(dict(qualified=True,exact_reference=True,regions=report,dose=dose,trace_norms=norms,predicted_equal_ab_norm=float(norm[0,0]),actual_final_field_identical=True));print(seed,j+1,cases[-1],flush=True)
        return dict(seed=seed,physical_ticks=ticks,warm_ticks=64,warm_spikes=warm,case_results=cases,rollback_exact=True,source_receipts=len(receipts),magnitude_bound=scale.bound,held_actor_cases=len(cases),source_generation_unchanged=owner.digest()==generation)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1);rs,manifest=rows(a.assets,a.limit);seq=sequences(rs);seeds=(301101,301111,301121);results=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in seeds:
        if any(z['seed']==seed for z in results):continue
        data=temporal_models(seed,seq);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:result=run(core,seed,seq,data);results.append(result)
        finally:core.close()
        report=dict(scope='actual source temporal order, physiological voltage-only slow trace, same endpoint and delay, fixed pulse transient conductance vs permute/reset/none; detached candidate',source='https://doi.org/10.1089/big.2016.0028',research=['https://doi.org/10.1038/nn.4546','https://doi.org/10.1126/science.1150769','https://doi.org/10.1371/journal.pbio.3001436'],manifest=manifest,total_sequences=len(seq),panels=results,complete=len(results)==len(seeds));t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
