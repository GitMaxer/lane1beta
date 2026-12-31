"""M108 native chart-bound source correction at tick boundary with current authority.
Fixed 64D cue and Theta, live M-only revision; independent continuation oracle.
"""
from pathlib import Path
import argparse,json,random
from copy import deepcopy
import numpy as np
import torch
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_scope_operator import Native,ASSETS
from .receipt_goal_patterns import patterns
from .goal_field_receipt import resolve,admit
from .goal_chart_correction import correct
from .benchmark_goal_chart_correction import repeats
from .goal_context_owner import transition_source
from .live_field_rebind import rebind
from .bound_field_lease import begin_bound
from .goal_generation_authority import GenerationAuthority
from .charted_field_binding import prepare,bind
from .receipt_native_handoff import install
from .live_field_lease import begin,physical_image,equal_image
from .local_dendritic_intervention import unit,pin
from .branch_local_credit import measured_voltage,train_branch
from .benchmark_learned_flat import expanded
from ziwago.organism.trainer_handoff import data_sha256
def run(core,seed,width,train,held,info,events,repeat):
    owner,registry=info['owner'],info['registry'];op=owner.digest();rp=registry.digest();kw=dict(expected_owner=op,expected_registry=rp)
    plan=prepare(owner,registry,**kw,namespace=seed);pp=plan.digest()
    for row in train+held:
        b=bind(plan,owner,registry,row['receipt'],row['raw'],row['cue'],**kw,expected_plan=pp,expected_receipt=row['receipt'].digest());assert b is not None;row['bound_m']=np.asarray(b.field)
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    warm_phrases=("standing","sitting","lying","move from standing to sitting",
                  "move from sitting to lying","stand up from lying",
                  "sit up from lying","stand up from sitting")
    warm_ticks=0;warm_spikes=0.;warm_eventful=0
    before_warm=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    for phrase in warm_phrases:
        stimulus=core.compute_stimulus_vec64(core.encode_text(phrase))
        for _ in range(8):
            out=core._single_tick_cortical_step(stimulus,hippocampal_learning_override=False);v=float(out.zone_spikes.detach().float().sum());warm_spikes+=v;warm_eventful+=int(v>0);warm_ticks+=1
    assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(before_warm[0]+warm_ticks,before_warm[1]+warm_ticks)
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();root=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate();columns=core.moe_cortex.columns;stock=[c.dendrite for c in columns]
    def restore():
        for c,d in zip(columns,stock):c.dendrite=d
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert digest()==root
    scale=float(np.quantile([np.linalg.norm(r['teacher']) for r in train],.90))
    def gain(x):return max(1e-8,2.*min(np.linalg.norm(x)/max(scale,1e-12),1.))
    def raw_input(c,z):return torch.from_numpy(np.concatenate((c,gain(z)*unit(z)*np.linalg.norm(c))).astype(np.float32))[None,:]
    states=[];branch_ticks=0
    for i,d in enumerate(stock):
        init=expanded(d,width,seed+86031+i);teacher=deepcopy(init);g=torch.Generator().manual_seed(seed+86131+i);teacher.w_syn[:,64:]=torch.randn(teacher.w_syn[:,64:].shape,generator=g)*(.9/(width/teacher.k)**.5)*(torch.arange(teacher.k)[:,None]==teacher.mask[64:][None,:])
        t=[measured_voltage(teacher,raw_input(r['cue'],r['teacher'])) for r in train];branch_ticks+=len(t)
        x=[]
        for r in train:
            f=resolve(owner,registry,r['receipt'],r['raw'],r['cue'],expected_owner=op,expected_registry=rp,expected_receipt=r['receipt'].digest());assert f is not None
            x.append(raw_input(r['cue'],r['bound_m']))
        tree=deepcopy(init)
        for _ in range(18):
            for a,b in zip(x,t):train_branch(tree,a,b,eta=.02);branch_ticks+=1
        assert torch.equal(tree.w_syn[:,:64],d.w_syn);states.append((tree.mask[64:].clone(),tree.w_syn[:,64:].clone()))
    assert digest()==root
    ticks=16;total=0
    def collect(q):
        nonlocal total
        s=[];m=[];router=[];v=[];x=torch.as_tensor(q,dtype=core.moe_cortex.w_router.dtype)
        for _ in range(ticks):
            out=core._single_tick_cortical_step(x,hippocampal_learning_override=False);f=out.zone_event_frames[-1]
            s.append(out.zone_spikes.detach().float().cpu().contiguous().numpy().reshape(-1).copy());m.append(out.mesh_activity.detach().float().cpu().contiguous().numpy().reshape(-1).copy());router.append(f.router_input.detach().float().cpu().contiguous().numpy().reshape(-1).copy());v.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        total+=ticks;return tuple(np.stack(t) for t in (s,m,router,v))
    src={(v['source']):(u,k) for (u,k),v in events.items()}
    def correction(row):
        old=next((x for x in info['evidence'] if x.digest() in row['receipt'].proof and x.role=='transition_fit' and src[x.group] in repeat),None)
        if old is None:return None
        new=repeat[src[old.group]];rep=transition_source(new['source'],old.participant,old.role,old.state,old.goal,new['before'],new['after'])
        o,r,_,proof=correct(owner,registry,info['evidence'],old.group,rep,expected_owner=op,expected_registry=rp,expected_old_source=old.digest())
        rec=admit(o,r,row['raw'],row['cue'],expected_owner=o.digest(),expected_registry=r.digest());assert rec is not None
        if rec.field==row['receipt'].field:return None
        p=prepare(o,r,expected_owner=o.digest(),expected_registry=r.digest(),namespace=seed);b=bind(p,o,r,rec,row['raw'],row['cue'],expected_owner=o.digest(),expected_registry=r.digest(),expected_plan=p.digest(),expected_receipt=rec.digest());assert b is not None
        return o,r,rec,old,rep,b
    def episode(row,kind,cur):
        restore();receipt=row['receipt'];q=np.asarray(row['cue']).copy();raw=np.asarray(row['raw']).copy();kw=dict(expected_owner=op,expected_registry=rp,expected_receipt=receipt.digest())
        auth=GenerationAuthority(owner,registry,expected_owner=op,expected_registry=rp);lease=begin_bound(columns,auth,receipt,raw,q,namespace=seed,seed=seed+86031,gain=gain(row['bound_m']),pretrained=states);assert lease is not None and lease.enforce(raw,q)
        prefix=collect(q);images=[physical_image(c.dendrite) for c in columns];oldtheta=[(c.dendrite.mask.clone(),c.dendrite.w_syn.clone(),c.dendrite.alpha.clone(),c.dendrite.w_apical_gate.clone()) for c in columns]
        o,r,rec,old,new,bound=cur;ck=dict(expected_owner=o.digest(),expected_registry=r.digest(),expected_receipt=rec.digest())
        assert resolve(o,r,receipt,raw,q,expected_owner=o.digest(),expected_registry=r.digest(),expected_receipt=receipt.digest()) is None
        if kind=='rebind':
            _,_,p=auth.correct(info['evidence'],old.group,new,expected_pin=auth.pin(),expected_old_source=old.digest());assert p.owner==o.digest() and p.registry==r.digest()
            assert lease.refresh(rec,raw,q,gain=gain(bound.field)) and lease.enforce(raw,q) and lease.bound==bound
        elif kind=='reference':
            from .widened_dendrite import WidenedDendrite
            for i,(c,d,img) in enumerate(zip(columns,stock,images)):
                ref=deepcopy(d)
                for k,v in img.items():setattr(ref,k,deepcopy(v))
                c.dendrite=WidenedDendrite(ref,torch.as_tensor(bound.field,dtype=ref.w_syn.dtype),seed=seed+86031+i,gain=gain(bound.field),pretrained=states[i])
        else:assert lease.enforce(raw,q)
        continuity=all(equal_image(physical_image(c.dendrite),img) for c,img in zip(columns,images))
        frozen=all(all(torch.equal(t,getattr(c.dendrite,k)) for t,k in zip(tup,('mask','w_syn','alpha','w_apical_gate'))) for c,tup in zip(columns,oldtheta))
        post=collect(q);return prefix,post,continuity,frozen
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    results=[]
    try:
        # Prespecified selection by source availability and changed M only,
        # not held spike response; first four eligible rows.
        for row in held:
            cur=correction(row)
            if cur is None:continue
            a,b,c,d=episode(row,'rebind',cur);e,f,g,h=episode(row,'reference',cur);i,j,k,l=episode(row,'continue',cur)
            results.append(dict(field_delta=float(np.linalg.norm(np.asarray(cur[2].field)-row['receipt'].field)),prefix_exact=same(a,e) and same(a,i),continuity_exact=c and g and k,frozen_theta=d and h and l,reference_exact=same(b,f),stale_spikes_distinct=bool(np.any(b[0]!=j[0])),stale_mesh_mse=float(np.mean((b[1]-j[1])**2)),stale_branch_rms=float(np.sqrt(np.mean((b[3]-j[3])**2)))))
            if len(results)==4:break
        return dict(seed=seed,width=width,warm_ticks=warm_ticks,warm_spikes=warm_spikes,warm_eventful_ticks=warm_eventful,train=len(train),held=len(held),evaluated=len(results),train_route=info['train'],held_route=info['held'],physical_ticks=total,local_branch_ticks=branch_ticks,rollback_exact=True,results=results)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);events,users=load(a.assets/'hapt'/'hapt.zip');repeat=repeats(a.assets/'hapt'/'hapt.zip',events);rows=[]
    for seed,width in ((86101,256),(86111,512)):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);n=Native(a.assets,seed);tr,te,info=patterns(seed,width,'strict',events,users,n)
        if not tr or not te:rows.append(dict(seed=seed,qualified=False,train=len(tr),held=len(te)));continue
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:r=run(core,seed,width,tr,te,info,events,repeat);rows.append(r);print(r,flush=True)
        finally:core.close()
    a.out.write_text(json.dumps(dict(scope='actual warm Flat source-current chart binding correction, M-only change, fixed Theta, 16 post ticks, independent reference',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=rows),indent=2,sort_keys=True)+'\n')
