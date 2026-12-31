"""M117 full warm Flat correction-specific authority and native credit.
Current correction transaction determines allowed chart automatically;
all other current charts protected. Actual HAPT repeat, independent
participant teacher, held full native trace, exact restore.
"""
import argparse,json,random
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_scope_operator import Native,ASSETS
from .receipt_goal_patterns import patterns
from .benchmark_goal_chart_correction import repeats
from .goal_context_owner import transition_source
from .goal_chart_correction import correct
from .goal_field_receipt import admit
from .goal_generation_authority import GenerationAuthority
from .local_dendritic_intervention import unit,pin
from .branch_local_credit import train_branch,measured_voltage
from .benchmark_learned_flat import expanded
from .widened_dendrite import WidenedDendrite
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,width,tr,te,info,ev,repeat):
    o,r=info['owner'],info['registry'];rows=info['evidence'];kw=dict(expected_owner=o.digest(),expected_registry=r.digest());auth0=GenerationAuthority(o,r,**kw);pp=auth0.prepare_binding(seed);src={v['source']:k for k,v in ev.items()}
    for q in tr+te:
        b=auth0.bind_field(q['receipt'],q['raw'],q['cue'],expected_plan=pp,expected_receipt=q['receipt'].digest());assert b is not None;q['chart']=b.chart;q['before_m']=np.asarray(b.field)
    scale=float(np.quantile([np.linalg.norm(q['teacher']) for q in tr],.90))
    def gain(z):return max(1e-8,2.*min(np.linalg.norm(z)/max(scale,1e-12),1.))
    def aff(row,z):return torch.from_numpy(np.concatenate((row['cue'],gain(z)*unit(z)*np.linalg.norm(row['cue']))).astype(np.float32))[None,:]
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    warm_spikes=0.
    for phrase in ("standing","sitting","lying","move from standing to sitting","move from sitting to lying","stand up from lying","sit up from lying","stand up from sitting"):
        stimulus=core.compute_stimulus_vec64(core.encode_text(phrase))
        for _ in range(8):warm_spikes+=float(core._single_tick_cortical_step(stimulus,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();root=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate();columns=core.moe_cortex.columns;stock=[c.dendrite for c in columns]
    def restore():
        for c,d in zip(columns,stock):c.dendrite=d
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert digest()==root
    teacher_states=[];base_states=[];target_maps=[];frozen=[];local=0;physical=0
    for i,d in enumerate(stock):
        init=expanded(d,width,seed+117031+i);teacher=deepcopy(init);g=torch.Generator().manual_seed(seed+117131+i);teacher.w_syn[:,64:]=torch.randn(teacher.w_syn[:,64:].shape,generator=g)*(.9/(width/teacher.k)**.5)*(torch.arange(teacher.k)[:,None]==teacher.mask[64:][None,:])
        t={id(q):measured_voltage(teacher,aff(q,q['teacher'])) for q in tr+te};local+=len(t)
        for _ in range(36):
            for q in tr:train_branch(init,aff(q,q['before_m']),t[id(q)],eta=.02);local+=1
        frozen.append(init);base_states.append((init.mask[64:].clone(),init.w_syn[:,64:].clone()));teacher_states.append((teacher.mask[64:].clone(),teacher.w_syn[:,64:].clone()));target_maps.append(t)
    ticks=16
    def collect(row,z,states):
        nonlocal physical
        restore()
        for i,c in enumerate(columns):c.dendrite=WidenedDendrite(c.dendrite,torch.as_tensor(z,dtype=c.dendrite.w_syn.dtype),seed=seed+117031+i,gain=gain(z),pretrained=states[i])
        theta=[pin(c.dendrite.w_syn) for c in columns];s=[];m=[];v=[];x=torch.as_tensor(row['cue'],dtype=core.moe_cortex.w_router.dtype)
        for _ in range(ticks):
            q=core._single_tick_cortical_step(x,hippocampal_learning_override=False);s.append(q.zone_spikes.detach().float().cpu().contiguous().numpy().reshape(-1).copy());m.append(q.mesh_activity.detach().float().cpu().contiguous().numpy().reshape(-1).copy());v.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        assert theta==[pin(c.dendrite.w_syn) for c in columns];physical+=ticks;return tuple(np.stack(t) for t in (s,m,v))
    result=[]
    try:
        # First two eligible source charts in canonical owner order, fixed
        # before any measured outcome. No held selection for solver.
        for c in o.charts:
            key=(c.state,c.goal);A=[q for q in tr if q['chart']!=key];B=[q for q in tr if q['chart']==key];Ah=[q for q in te if q['chart']!=key];Bh=[q for q in te if q['chart']==key]
            if min(map(len,(A,B,Ah,Bh)))<2 or len(set(q['subject'] for q in B))<2:continue
            old=next((x for x in rows if x.group in c.groups and x.role=='transition_fit' and src[x.group] in repeat),None)
            if old is None:continue
            obs=repeat[src[old.group]];new=transition_source(obs['source'],old.participant,old.role,old.state,old.goal,obs['before'],obs['after'])
            oo,nr,_,proof=correct(o,r,rows,old.group,new,**kw,expected_old_source=old.digest());nk=dict(expected_owner=oo.digest(),expected_registry=nr.digest())
            auth=GenerationAuthority(o,r,**kw);_,correction,p1=auth.correct(rows,old.group,new,expected_pin=auth.pin(),expected_old_source=old.digest());assert correction==proof
            plan=auth.prepare_binding(seed);ref={}
            for q in A+B+Ah+Bh:
                z=admit(oo,nr,q['raw'],q['cue'],**nk);assert z is not None;b=auth.bind_field(z,q['raw'],q['cue'],expected_plan=plan,expected_receipt=z.digest());assert b is not None and b.chart==q['chart']
                if q['chart']!=key:assert np.array_equal(b.field,q['before_m'])
                ref[id(q)]=(z,np.asarray(b.field))
            Ah=Ah[:4];Bh=Bh[:4];held=Ah+Bh;after_states=[];fits=[];vm0=[];vm1=[]
            for init,t in zip(frozen,target_maps):
                tree=deepcopy(init);g=auth.compile_correction_guard(tree,correction,[(ref[id(q)][0],q['raw'],q['cue']) for q in A],namespace=seed,scale=scale)
                vm0.append([float((measured_voltage(tree,aff(q,ref[id(q)][1]))-t[id(q)]).square().mean()) for q in held]);local+=len(held)
                w=tree.w_syn.clone()
                q=B[0]
                try:g.step(tree,q['receipt'],q['raw'],q['cue'],t[id(q)])
                except ValueError:pass
                else:raise AssertionError('stale source accepted')
                assert torch.equal(w,tree.w_syn)
                fit=g.fit(tree,[(ref[id(q)][0],q['raw'],q['cue']) for q in B],[t[id(q)] for q in B],groups=[q['subject'] for q in B]);fits.append(fit);local+=fit['local_evals']
                vm1.append([float((measured_voltage(tree,aff(q,ref[id(q)][1]))-t[id(q)]).square().mean()) for q in held]);local+=len(held)
                assert torch.equal(w[:,:64],tree.w_syn[:,:64]);after_states.append((tree.mask[64:].clone(),tree.w_syn[:,64:].clone()))
            truth=[collect(q,q['teacher'],teacher_states) for q in held];first=[collect(q,ref[id(q)][1],base_states) for q in held];after=[collect(q,ref[id(q)][1],after_states) for q in held]
            def metric(a,vm):
                ix=list(range(len(Ah),len(held)));s=np.stack([a[j][0] for j in ix]);m=np.stack([a[j][1] for j in ix]);v=np.stack([a[j][2] for j in ix]);ts=np.stack([truth[j][0] for j in ix]);tm=np.stack([truth[j][1] for j in ix]);tv=np.stack([truth[j][2] for j in ix])
                return dict(spike_hamming=float(np.mean(s!=ts)),mesh_mse=float(np.mean((m-tm)**2)),branch_mse=float(np.mean((v-tv)**2)),local_voltage_mse=float(np.mean(np.asarray(vm)[:,ix])))
            result.append(dict(chart=list(key),counts=[len(A),len(B),len(Ah),len(Bh)],fits=fits,old_spikes_exact=sum(np.array_equal(a[0],b[0]) for a,b in zip(first[:len(Ah)],after[:len(Ah)])),old_mesh_exact=sum(np.array_equal(a[1],b[1]) for a,b in zip(first[:len(Ah)],after[:len(Ah)])),old_voltage_max_delta=float(max(np.max(abs(a[2]-b[2])) for a,b in zip(first[:len(Ah)],after[:len(Ah)]))),before=metric(first,vm0),after=metric(after,vm1),stale_receipt_refused=True))
            if len(result)==2:break
        return dict(seed=seed,width=width,corrections=result,physical_ticks=physical,local_branch_ticks=local,warm_ticks=64,warm_spikes=warm_spikes,rollback_exact=True)
    finally:restore()

if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);path=a.assets/'hapt'/'hapt.zip';ev,users=load(path);reps=repeats(path,ev);out=[]
    for seed,width in ((86101,256),(107101,256)):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);native=Native(a.assets,seed);tr,te,info=patterns(seed,width,'strict',ev,users,native);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:z=run(core,seed,width,tr,te,info,ev,reps);out.append(z);print(z,flush=True)
        finally:core.close()
    a.out.write_text(json.dumps(dict(scope='actual warm Flat authoritative correction-specific guard and local calibrated inverse physics credit, held physical traces, no output readout',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=out),indent=2,sort_keys=True)+'\n')
