"""M182: observed new lexical microzone drives real warm Flat.
M176 protocol reused with actual learned source-qualified cue and no held demo.
"""
import argparse,json,random
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from .benchmark_demonstration_lifecycle import prepare
from .benchmark_hapt_effects import load,HAPT_SHA,vector
from .benchmark_hapt_directed_roles import STATES
from .benchmark_corpus_directed_prediction import GOALS,CAL_BAD
from .goal_context_owner import state_source,transition_source,negative_source,issue_registry,build,numeric,frame
from .active_demonstration_authority import observe,register,retire,DemonstrationAuthority
from .demonstration_transcript import admit
from .active_cue_native_lease import begin
from .active_cue_microzone import ActiveCueMemory
from .benchmark_active_cue_microzone import run as context
from .benchmark_active_lexical_morphogenesis import NEW
from .live_field_lease import physical_image,equal_image
from .local_dendritic_intervention import unit,pin
from .widened_dendrite import WidenedDendrite
from .benchmark_learned_flat import expanded
from .branch_local_credit import train_branch,measured_voltage
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,events,users,ids,rep,grammar,lexical):
    ctx=context(seed,events,users,ids,rep,grammar,lexical,return_context=True)
    au,reg,o,rows,frames,kw,train=(ctx[k] for k in ('a','reg','o','evidence','frames','kw','train'))
    memory,ep=ctx['memory'],ctx['encoder_pin']
    def cue(q):return core.compute_stimulus_vec64(core.encode_text(q)).detach().float().cpu().numpy().reshape(-1).copy()
    for r,a in zip(train,[a for _ in range(6) for a in STATES]):r['cue']=cue(GOALS[STATES[a][1]][0])
    held=[dict(cue=cue(q),field=np.asarray(r.field),receipt=r,request=ids[q],cg=cg,event=ev,x=x,correct=good) for r,q,cg,ev,x,good in ctx['receipts']]
    if not held:return dict(seed=seed,qualified=False,eligible=0)
    selected=held[:4]
    # The unacquired memory has no candidate; identical trained extension
    # with zero rich drive will serve as the M-only physical counterfactual.
    empty=ActiveCueMemory(au,memory._encode,ep,namespace=seed)
    assert all(empty.query(r['request'],r['cg'],expected=empty.pin(),expected_encoder=ep) is None for r in selected)
    oldpin=memory.pin();mk=dict(expected=oldpin,expected_encoder=ep)
    # Choose retirement using source-current route disappearance only.
    # No held outcome or spike measure enters this selection.
    withdrawn=None
    for target in sorted({g for r in ctx['learned'] for g in r['tg']}):
        nf=retire(frames,target,expected=kw['expected_frames'])
        nk=dict(kw,expected_frames=nf.digest())
        new=DemonstrationAuthority(o,reg,rows,nf,**{k:v for k,v in nk.items() if k!='min_participants'})
        staged=deepcopy(memory);p2=staged.refresh(new,expected=oldpin)
        candidate=next((r for r in selected if staged.query(r['request'],r['cg'],expected=p2,expected_encoder=ep) is None),None)
        if candidate is not None:withdrawn=(target,staged,p2,candidate);break
    assert withdrawn is not None
    # Measurement target revealed only after population selected.
    for r in selected:r['teacher']=np.asarray(vector(r['event']['after'],r['event']['before'],256,'boundary_state'))-r['x']
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    warm_spikes=0.
    for q in ('standing','sitting','lying','move from standing to sitting','stay seated','stand upright','remain standing','lie on the floor'):
        x=core.compute_stimulus_vec64(core.encode_text(q))
        for _ in range(8):warm_spikes+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();root=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate();columns=core.moe_cortex.columns;stock=[c.dendrite for c in columns]
    def restore():
        for c,d in zip(columns,stock):c.dendrite=d
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert digest()==root
    scale=float(np.quantile([np.linalg.norm(r['teacher']) for r in train],.90))
    def gain(x):return max(1e-8,2.*min(np.linalg.norm(x)/max(scale,1e-12),1.))
    def aff64(r,z):return np.concatenate((r['cue'],gain(z)*unit(z)*np.linalg.norm(r['cue'])))
    def aff(r,z):return torch.from_numpy(aff64(r,z).astype(np.float32))[None,:]
    rand=np.random.default_rng(seed+182000);perm=rand.permutation(256);sign=rand.choice((-1,1),size=256)
    def rotate(z):return np.asarray(z)[perm]*sign
    fields=[r['field'] for r in train]
    def mispair(z,i):
        opts=[fields[(i+j)%len(fields)] for j in range(len(fields)) if not np.array_equal(fields[(i+j)%len(fields)],z) and np.linalg.norm(fields[(i+j)%len(fields)])>1e-12]
        return unit(opts[0])*np.linalg.norm(z) if opts else rotate(z)
    actual=np.stack([aff64(r,r['field']) for r in train+selected]);rot=np.stack([aff64(r,rotate(r['field'])) for r in train+selected]);gd=float(np.max(abs(actual@actual.T-rot@rot.T)));assert gd<=1e-10*max(1.,float(np.max(abs(actual@actual.T))))
    modes=('actual','rotated','mispaired');states={m:[] for m in modes};teacher_states=[];local=physical_ticks=0;training={m:0 for m in modes}
    for i,d in enumerate(stock):
        init=expanded(d,256,seed+182031+i);teacher=deepcopy(init);g=torch.Generator().manual_seed(seed+182131+i);teacher.w_syn[:,64:]=torch.randn(teacher.w_syn[:,64:].shape,generator=g)*(.9/(256/teacher.k)**.5)*(torch.arange(teacher.k)[:,None]==teacher.mask[64:][None,:])
        t=[measured_voltage(teacher,aff(r,r['teacher'])) for r in train];local+=len(t)
        for mode in modes:
            tree=deepcopy(init)
            for _ in range(12):
                for j,(r,y) in enumerate(zip(train,t)):
                    z=r['field'] if mode=='actual' else rotate(r['field']) if mode=='rotated' else mispair(r['field'],j)
                    train_branch(tree,aff(r,z),y,eta=.02);training[mode]+=1;local+=1
            assert torch.equal(tree.w_syn[:,:64],init.w_syn[:,:64]);states[mode].append((tree.mask[64:].clone(),tree.w_syn[:,64:].clone()))
        teacher_states.append((teacher.mask[64:].clone(),teacher.w_syn[:,64:].clone()))
    assert len(set(training.values()))==1
    def install(field,pretrained):
        for i,c in enumerate(columns):c.dendrite=WidenedDendrite(stock[i],torch.as_tensor(field,dtype=stock[i].w_syn.dtype),seed=seed+182031+i,gain=gain(field),pretrained=pretrained[i])
    def collect(row,n,lease=None):
        nonlocal physical_ticks
        theta=[pin(c.dendrite.w_syn) for c in columns];s=[];m=[];v=[];x=torch.as_tensor(row['cue'],dtype=core.moe_cortex.w_router.dtype)
        for _ in range(n):
            if lease is not None:assert lease.enforce(memory,row['request'],row['cg'],expected_receipt=row['receipt'].digest(),**mk)
            z=core._single_tick_cortical_step(x,hippocampal_learning_override=False);s.append(z.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());m.append(z.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());v.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        assert theta==[pin(c.dendrite.w_syn) for c in columns];physical_ticks+=n;return tuple(np.stack(t) for t in (s,m,v))
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    def lease_start(row):
        return begin(columns,memory,row['receipt'],row['request'],row['cg'],seed=seed+182031,gain=gain(row['field']),pretrained=states['actual'],expected_receipt=row['receipt'].digest(),**mk)
    cases=[];ticks=16
    try:
        for j,r in enumerate(selected):
            f=r['field'];restore();lease=lease_start(r);assert lease is not None;real=collect(r,ticks,lease)
            restore();install(f,states['actual']);ref=collect(r,ticks);assert same(real,ref)
            restore();install(rotate(f),states['rotated']);rotated=collect(r,ticks)
            restore();install(mispair(f,j),states['mispaired']);wrong=collect(r,ticks)
            restore();baseline=collect(r,ticks)
            restore();install(f,states['actual']);frozen_theta=[pin(c.dendrite.w_syn) for c in columns]
            for c in columns:c.dendrite.rich.zero_()
            absent=collect(r,ticks);assert frozen_theta==[pin(c.dendrite.w_syn) for c in columns]
            restore();install(r['teacher'],teacher_states);truth=collect(r,ticks)
            def metric(z):return dict(branch_mse=float(np.mean((z[2]-truth[2])**2)),mesh_mse=float(np.mean((z[1]-truth[1])**2)),spike_hamming=float(np.mean(z[0]!=truth[0])))
            cases.append(dict(correct_observed_route=r['correct'],exact_reference=True,spike_changed=not np.array_equal(real[0],baseline[0]),same_theta_m_only_spike_changed=not np.array_equal(real[0],absent[0]),same_theta_m_only_branch_rms=float(np.sqrt(np.mean((real[2]-absent[2])**2))),metrics=dict(actual=metric(real),rotated=metric(rotated),mispaired=metric(wrong),stock=metric(baseline),same_theta_no_m=metric(absent))))
        target,new,p2,r=withdrawn;f=r['field']
        restore();lease=lease_start(r);prefix=collect(r,16,lease);image=[physical_image(c.dendrite) for c in columns]
        assert not lease.enforce(new,r['request'],r['cg'],expected_receipt=r['receipt'].digest(),expected=p2,expected_encoder=ep)
        assert all(equal_image(a,physical_image(c.dendrite)) for a,c in zip(image,columns));post=collect(r,64)
        restore();install(f,states['actual']);ref_prefix=collect(r,16);imgs=[physical_image(c.dendrite) for c in columns]
        for c,d,img in zip(columns,stock,imgs):
            z=deepcopy(d)
            for k,v in img.items():setattr(z,k,deepcopy(v))
            c.dendrite=z
        ref_post=collect(r,64)
        restore();install(f,states['actual']);stale_prefix=collect(r,16);stale=collect(r,64);assert same(prefix,ref_prefix) and same(prefix,stale_prefix) and same(post,ref_post)
        return dict(seed=seed,qualified=True,eligible=len(held),acquired=len(ctx['learned']),eligible_correct=sum(r['correct'] for r in held),cases=cases,gram_delta=gd,train_updates=training,physical_ticks=physical_ticks,local_branch_ticks=local,warm_ticks=64,warm_spikes=warm_spikes,rollback_exact=True,revocation=dict(stale_rejected=True,physical_continuity=True,reference_exact=True,branch_rms=float(np.sqrt(np.mean((post[2]-stale[2])**2))),mesh_rms=float(np.sqrt(np.mean((post[1]-stale[1])**2))),spike_difference=not np.array_equal(post[0],stale[0]),first_spike_difference=next((i+1 for i,(x,y) in enumerate(zip(post[0],stale[0])) if not np.array_equal(x,y)),None)))
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1);events,users=load(a.assets/'hapt'/'hapt.zip');ids,rep,grammar,lexical,info=prepare(a.assets,extra=tuple(q for v in NEW.values() for q in v))
    out=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in (171101,171111,171121):
        if any(z['seed']==seed for z in out):continue
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:z=run(core,seed,events,users,ids,rep,grammar,lexical);out.append(z);print(z,flush=True)
        finally:core.close()
        result=dict(scope='source-qualified acquired cue native warm Flat; held current participant without further demonstration; same-Theta zero-M and equal Gram sham; physical retirement; no free response',source='https://doi.org/10.24432/C54G7M',hapt_sha=HAPT_SHA,operator=info,panels=out,complete=len(out)==3);tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');tmp.replace(a.out)
