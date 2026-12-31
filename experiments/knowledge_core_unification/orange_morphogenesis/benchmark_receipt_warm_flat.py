"""M88 warmed source receipt requalification immediately prior to disposable
actual native physical field installation. Revoke/mismatch exact stock
bypass, trained local teacher on independent physical observations.
"""
from pathlib import Path
import argparse,json,random
from copy import deepcopy
import numpy as np
import torch
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_scope_operator import Native,ASSETS
from .receipt_goal_patterns import patterns
from .goal_field_receipt import resolve
from .receipt_native_handoff import install
from .local_dendritic_intervention import unit,pin
from .branch_local_credit import measured_voltage,train_branch
from .benchmark_learned_flat import expanded
from ziwago.organism.trainer_handoff import data_sha256
def run(core,seed,width,train,held,info):
    owner,registry=info['owner'],info['registry'];op=owner.digest();rp=registry.digest()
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
            x.append(raw_input(r['cue'],f))
        tree=deepcopy(init)
        for _ in range(18):
            for a,b in zip(x,t):train_branch(tree,a,b,eta=.02);branch_ticks+=1
        assert torch.equal(tree.w_syn[:,:64],d.w_syn);states.append((tree.mask[64:].clone(),tree.w_syn[:,64:].clone()))
    assert digest()==root
    ticks=8;total=0
    def episode(row,kind):
        nonlocal total
        restore();receipt=row['receipt'];q=np.asarray(row['cue']).copy();raw=np.asarray(row['raw']).copy();current=owner;curpin=op
        if kind=='revoke':
            group=next(g for g,d in registry.rows if d in receipt.proof and g not in owner.global_groups)
            current=owner.revoke(group,registry,expected_owner=op,expected_registry=rp);curpin=current.digest()
        if kind=='frame_change':raw[0,0]+=.001
        if kind in ('cue_change','cue_changed_stock'):q[0]+=.001
        if kind in ('stock','cue_changed_stock'):active=False
        else:active,_=install(columns,current,registry,receipt,raw,q,expected_owner=curpin,expected_registry=rp,expected_receipt=receipt.digest(),seed=seed+86031,gain=gain(receipt.field),pretrained=states)
        assert active==(kind=='valid')
        if not active:assert all(c.dendrite is d for c,d in zip(columns,stock))
        s=[];m=[];router=[];v=[];x=torch.as_tensor(q,dtype=core.moe_cortex.w_router.dtype)
        for _ in range(ticks):
            out=core._single_tick_cortical_step(x,hippocampal_learning_override=False);f=out.zone_event_frames[-1]
            s.append(out.zone_spikes.detach().float().cpu().contiguous().numpy().reshape(-1).copy());m.append(out.mesh_activity.detach().float().cpu().contiguous().numpy().reshape(-1).copy());router.append(f.router_input.detach().float().cpu().contiguous().numpy().reshape(-1).copy());v.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        total+=ticks;return tuple(np.stack(t) for t in (s,m,router,v))
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    results=[]
    try:
        # Fixed selection of first four admitted held source cases, no
        # physical result filtering and no ground-truth action ID at install.
        for r in held[:4]:
            valid=episode(r,'valid');stock0=episode(r,'stock');rev=episode(r,'revoke');changed=episode(r,'frame_change');qc=episode(r,'cue_change');qs=episode(r,'cue_changed_stock')
            results.append(dict(revoke_exact_stock=same(rev,stock0),changed_frame_exact_stock=same(changed,stock0),changed_cue_exact_stock=same(qc,qs),router_prefix_equal=bool(np.array_equal(valid[2][0],stock0[2][0])),branch_rms=float(np.sqrt(np.mean((valid[3]-stock0[3])**2))),spikes_distinct=bool(np.any(valid[0]!=stock0[0])),mesh_difference=float(np.mean((valid[1]-stock0[1])**2))))
        return dict(seed=seed,width=width,warm_ticks=warm_ticks,warm_spikes=warm_spikes,warm_eventful_ticks=warm_eventful,train=len(train),held=len(held),evaluated=len(results),train_route=info['train'],held_route=info['held'],physical_ticks=total,local_branch_ticks=branch_ticks,rollback_exact=True,results=results)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed,width in ((86101,256),(86111,512)):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);n=Native(a.assets,seed);tr,te,info=patterns(seed,width,'strict',events,users,n)
        if not tr or not te:rows.append(dict(seed=seed,qualified=False,train=len(tr),held=len(te)));continue
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:r=run(core,seed,width,tr,te,info);rows.append(r);print(r,flush=True)
        finally:core.close()
    a.out.write_text(json.dumps(dict(scope='actual warmed small Flat receipt-qualified field install, stale/changed input exact stock bypass, same M86 sources',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=rows),indent=2,sort_keys=True)+'\n')
