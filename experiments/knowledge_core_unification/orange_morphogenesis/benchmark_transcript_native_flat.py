"""M176 actual prospective clarification enters warmed full Flat.
Train only source FIT transitions; held outcome never selects candidates.
Equal-norm full Gram isometry and mispaired controls trained equally.
Source retirement before next tick, no restore of physical past on revoke.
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
from .transcript_native_lease import begin
from .live_field_lease import physical_image,equal_image
from .local_dendritic_intervention import unit,pin
from .widened_dendrite import WidenedDendrite
from .benchmark_learned_flat import expanded
from .branch_local_credit import train_branch,measured_voltage
from ziwago.organism.trainer_handoff import data_sha256

def data(core,seed,events,users,ids,rep,grammar,lexical):
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));parts={'state_fit':u[:6],'state_cal':u[6:10],'transition_fit':u[10:16],'transition_cal':u[16:20],'demo':u[20:23],'held':u[23:]}
    rows=[];obs=[]
    for role in ('state_fit','state_cal'):
        for p in parts[role]:
            for a,(b,g) in STATES.items():
                ev=events[p,a];forms=GOALS[b][:3] if role=='state_fit' else GOALS[b][3:5]
                rows.append(state_source(ev['source'],str(p),role,b,ev['before'],[rep[q] for q in forms]))
    for role in ('transition_fit','transition_cal'):
        for p in parts[role]:
            for a,(b,g) in STATES.items():
                ev=events[p,a];rows.append(transition_source(ev['source'],str(p),role,b,g,ev['before'],ev['after']))
    for q in CAL_BAD:rows.append(negative_source('authored:'+q,rep[q]))
    reg=issue_registry(HAPT_SHA,rows);rp=reg.digest();o=build(reg,rows,256,expected_registry=rp);op=o.digest()
    for part,role in [('demo','demonstration'),('held','current')]:
        for p in parts[part]:
            for a in STATES:
                ev=events[p,a];obs.append(observe(ev['source'],str(p),role,ev['before']))
    frames=register(HAPT_SHA,obs);kw=dict(expected_owner=op,expected_registry=rp,expected_frames=frames.digest(),min_participants=2);au=DemonstrationAuthority(o,reg,rows,frames,**{k:v for k,v in kw.items() if k!='min_participants'})
    physical={r.group:au._physical(r.raw) for r in frames.rows};charts={(c.state,c.goal):c for c in o.charts}
    def cue(q):return np.asarray(rep[q]) if core is None else core.compute_stimulus_vec64(core.encode_text(q)).detach().float().cpu().numpy().reshape(-1).copy()
    train=[]
    for p in parts['transition_fit']:
        for a,(b,g) in STATES.items():
            ev=events[p,a];x=numeric(frame(ev['before']),256)[0];teacher=np.asarray(vector(ev['after'],ev['before'],256,'boundary_state'))-x
            q=GOALS[g][0];train.append(dict(cue=cue(q),field=charts[b,g].predict(x),teacher=teacher))
    held=[]
    for p in parts['held']:
        for a,(b,g) in STATES.items():
            q=GOALS[g][6];src=events[p,a]['source'];cur,x=physical[src]
            if cur is None or grammar[q]!='positive' or lexical(q) is not None:continue
            a2=next(a0 for a0,(s,t) in STATES.items() if s==b and a0!=a);repeat=events[p,a2]['source']
            if physical[repeat][0]!=cur:continue
            trace=[];votes=[];conflict=False
            for person in parts['demo']:
                for a0 in (a0 for a0,(s,t) in STATES.items() if s==g):
                    ds=events[person,a0]['source'];trace.append(ds);z=physical[ds][0]
                    if z is None:continue
                    if votes and votes[0]!=z:conflict=True
                    votes.append(z);break
                if conflict or len(votes)>=2:break
            cg=(src,repeat);tg=tuple(trace);r=admit(au,ids[q],cg,tg,**kw)
            if r is None:continue
            # Only admitted candidate, before seeing held after; index/pair
            # order chooses cases, no outcome-based selection.
            held.append(dict(cue=cue(q),field=np.asarray(r.field),receipt=r,request=ids[q],cg=cg,tg=tg,event=events[p,a],x=x,correct=(cur,votes[0])==(b,g)))
    return au,reg,o,rows,frames,kw,train,held

def run(core,seed,events,users,ids,rep,grammar,lexical):
    au,reg,o,rows,frames,kw,train,held=data(core,seed,events,users,ids,rep,grammar,lexical)
    if not held:return dict(seed=seed,qualified=False,eligible=0)
    selected=held[:4]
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
    rand=np.random.default_rng(seed+176000);perm=rand.permutation(256);sign=rand.choice((-1,1),size=256)
    def rotate(z):return np.asarray(z)[perm]*sign
    fields=[r['field'] for r in train]
    def mispair(z,i):
        opts=[fields[(i+j)%len(fields)] for j in range(len(fields)) if not np.array_equal(fields[(i+j)%len(fields)],z) and np.linalg.norm(fields[(i+j)%len(fields)])>1e-12]
        return unit(opts[0])*np.linalg.norm(z) if opts else rotate(z)
    actual=np.stack([aff64(r,r['field']) for r in train+selected]);rot=np.stack([aff64(r,rotate(r['field'])) for r in train+selected]);gd=float(np.max(abs(actual@actual.T-rot@rot.T)));assert gd<=1e-10*max(1.,float(np.max(abs(actual@actual.T))))
    modes=('actual','rotated','mispaired');states={m:[] for m in modes};teacher_states=[];local=physical_ticks=0;training={m:0 for m in modes}
    for i,d in enumerate(stock):
        init=expanded(d,256,seed+176031+i);teacher=deepcopy(init);g=torch.Generator().manual_seed(seed+176131+i);teacher.w_syn[:,64:]=torch.randn(teacher.w_syn[:,64:].shape,generator=g)*(.9/(256/teacher.k)**.5)*(torch.arange(teacher.k)[:,None]==teacher.mask[64:][None,:])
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
        for i,c in enumerate(columns):c.dendrite=WidenedDendrite(stock[i],torch.as_tensor(field,dtype=stock[i].w_syn.dtype),seed=seed+176031+i,gain=gain(field),pretrained=pretrained[i])
    def collect(row,n,lease=None):
        nonlocal physical_ticks
        theta=[pin(c.dendrite.w_syn) for c in columns];s=[];m=[];v=[];x=torch.as_tensor(row['cue'],dtype=core.moe_cortex.w_router.dtype)
        for _ in range(n):
            if lease is not None:assert lease.enforce(au,row['request'],row['cg'],row['tg'],expected_receipt=row['receipt'].digest(),**kw)
            z=core._single_tick_cortical_step(x,hippocampal_learning_override=False);s.append(z.zone_spikes.detach().float().cpu().numpy().reshape(-1).copy());m.append(z.mesh_activity.detach().float().cpu().numpy().reshape(-1).copy());v.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        assert theta==[pin(c.dendrite.w_syn) for c in columns];physical_ticks+=n;return tuple(np.stack(t) for t in (s,m,v))
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    def lease_start(row):
        return begin(columns,au,row['receipt'],row['request'],row['cg'],row['tg'],seed=seed+176031,gain=gain(row['field']),pretrained=states['actual'],expected_receipt=row['receipt'].digest(),**kw)
    cases=[];ticks=16
    try:
        for j,r in enumerate(selected):
            f=r['field'];restore();lease=lease_start(r);assert lease is not None;real=collect(r,ticks,lease)
            restore();install(f,states['actual']);ref=collect(r,ticks);assert same(real,ref)
            restore();install(rotate(f),states['rotated']);rotated=collect(r,ticks)
            restore();install(mispair(f,j),states['mispaired']);wrong=collect(r,ticks)
            restore();baseline=collect(r,ticks)
            restore();install(r['teacher'],teacher_states);truth=collect(r,ticks)
            def metric(z):return dict(branch_mse=float(np.mean((z[2]-truth[2])**2)),mesh_mse=float(np.mean((z[1]-truth[1])**2)),spike_hamming=float(np.mean(z[0]!=truth[0])))
            cases.append(dict(correct_observed_route=r['correct'],exact_reference=True,spike_changed=not np.array_equal(real[0],baseline[0]),metrics=dict(actual=metric(real),rotated=metric(rotated),mispaired=metric(wrong),stock=metric(baseline))))
        r=selected[0];f=r['field'];target=r['tg'][0];nf=retire(frames,target,expected=kw['expected_frames']);nk=dict(kw,expected_frames=nf.digest());new=DemonstrationAuthority(o,reg,rows,nf,**{k:v for k,v in nk.items() if k!='min_participants'})
        restore();lease=lease_start(r);prefix=collect(r,16,lease);image=[physical_image(c.dendrite) for c in columns]
        assert not lease.enforce(new,r['request'],r['cg'],r['tg'],expected_receipt=r['receipt'].digest(),**nk)
        assert all(equal_image(a,physical_image(c.dendrite)) for a,c in zip(image,columns));post=collect(r,64)
        restore();install(f,states['actual']);ref_prefix=collect(r,16);imgs=[physical_image(c.dendrite) for c in columns]
        for c,d,img in zip(columns,stock,imgs):
            z=deepcopy(d)
            for k,v in img.items():setattr(z,k,deepcopy(v))
            c.dendrite=z
        ref_post=collect(r,64)
        restore();install(f,states['actual']);stale_prefix=collect(r,16);stale=collect(r,64);assert same(prefix,ref_prefix) and same(prefix,stale_prefix) and same(post,ref_post)
        return dict(seed=seed,qualified=True,eligible=len(held),eligible_correct=sum(r['correct'] for r in held),cases=cases,gram_delta=gd,train_updates=training,physical_ticks=physical_ticks,local_branch_ticks=local,warm_ticks=64,warm_spikes=warm_spikes,rollback_exact=True,revocation=dict(stale_rejected=True,physical_continuity=True,reference_exact=True,branch_rms=float(np.sqrt(np.mean((post[2]-stale[2])**2))),mesh_rms=float(np.sqrt(np.mean((post[1]-stale[1])**2))),spike_difference=not np.array_equal(post[0],stale[0]),first_spike_difference=next((i+1 for i,(x,y) in enumerate(zip(post[0],stale[0])) if not np.array_equal(x,y)),None)))
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1);events,users=load(a.assets/'hapt'/'hapt.zip');ids,rep,grammar,lexical,info=prepare(a.assets)
    out=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in (171101,171111,171121):
        if any(z['seed']==seed for z in out):continue
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:z=run(core,seed,events,users,ids,rep,grammar,lexical);out.append(z);print(z,flush=True)
        finally:core.close()
        result=dict(scope='source-qualified observed demonstration transcript native warm Flat; independent equal training budgets and physical continuity upon source retire; no free response',source='https://doi.org/10.24432/C54G7M',hapt_sha=HAPT_SHA,operator=info,panels=out,complete=len(out)==3);tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');tmp.replace(a.out)
