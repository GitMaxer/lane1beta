"""M112 exact old native path with qualified fine-resolution growth.
New residual consumes real added afferents, zero initial weights, only
extra weights trained. Matched duplicate control has identical extra
dimension/dose. Detached local teacher, no runtime speech or Mesh write.
"""
import argparse,json,random
from pathlib import Path
from copy import deepcopy
from hashlib import sha256
import numpy as np
import torch
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_scope_operator import Native,ASSETS
from .receipt_goal_patterns import patterns
from .goal_context_owner import build
from .qualified_resolution_residual import qualify_detail
from .local_dendritic_intervention import unit,pin
from .branch_local_credit import measured_voltage,train_branch
from .chart_span_guard import chart_guard
from .benchmark_learned_flat import expanded
from .widened_dendrite import WidenedDendrite
from .layered_dendrite import LayeredDendrite,grow_native,train_extra
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,tr,te,info):
    owner,r=info['owner'],info['registry'];op=owner.digest();rp=r.digest();hi=build(r,info['evidence'],512,expected_registry=rp);hp=hi.digest();inv=dict(r.rows)
    def chart(row):return next((c.state,c.goal) for c in owner.charts if set(inv[g] for g in c.groups)<=set(row['receipt'].proof))
    def transform(c,z):
        rng=np.random.default_rng(int.from_bytes(sha256(f'{seed}:goal:{c}'.encode()).digest()[:8],'little'));return np.asarray(z)[rng.permutation(256)]*rng.choice((-1.,1.),size=256)
    for row in tr+te:
        row['chart']=chart(row);row['base_m']=transform(row['chart'][1],row['bound']);d=qualify_detail(owner,hi,r,row['receipt'],row['raw'],row['cue'],expected_low=op,expected_high=hp,expected_registry=rp,expected_receipt=row['receipt'].digest());row['detail']=None if d is None else transform(row['chart'][1],d)
    stale=qualify_detail(owner,hi,r,tr[0]['receipt'],tr[0]['raw'],tr[0]['cue'],expected_low=op,expected_high=hp,expected_registry=rp,expected_receipt='stale')
    assert stale is None
    A=[x for x in tr if x['chart'][1]!='standing'];B=[x for x in tr if x['chart'][1]=='standing' and x['detail'] is not None];Ah=[x for x in te if x['chart'][1]!='standing'];Bh=[x for x in te if x['chart'][1]=='standing' and x['detail'] is not None]
    counts=list(map(len,(A,B,Ah,Bh)))
    if min(counts)<2:return dict(seed=seed,qualified=False,counts=counts)
    Ah=Ah[:4];Bh=Bh[:4];train=A+B;held=Ah+Bh;rows=train+held;N=len(A);M=len(B)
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
    scale=float(np.quantile([np.linalg.norm(r['teacher']) for r in train],.90));detail_scale=max(1e-12,float(np.quantile([np.linalg.norm(r['detail']) for r in B],.90)))
    def gain(x):return max(1e-8,2.*min(np.linalg.norm(x)/max(scale,1e-12),1.))
    def dg(row):return max(1e-8,min(np.linalg.norm(row['detail'])/detail_scale,1.))
    def aff(row,z):return torch.from_numpy(np.concatenate((row['cue'],gain(z)*unit(z)*np.linalg.norm(row['cue']))).astype(np.float32))[None,:]
    def extra_vec(row,mode):return row['detail'] if mode=='detail' else row['base_m']
    def aff_extra(row,mode):
        x=aff(row,row['base_m']);v=unit(extra_vec(row,mode))*np.linalg.norm(row['cue'])*dg(row)
        return torch.cat((x,torch.from_numpy(v.astype(np.float32))[None,:]),dim=1)
    teachers=[];initial=[];targets=[];local=0;physical=0
    for i,d in enumerate(stock):
        init=expanded(d,256,seed+112031+i);teacher=deepcopy(init);g=torch.Generator().manual_seed(seed+112131+i)
        teacher.w_syn[:,64:]=torch.randn(teacher.w_syn[:,64:].shape,generator=g)*(.9/(256/teacher.k)**.5)*(torch.arange(teacher.k)[:,None]==teacher.mask[64:][None,:])
        t=[measured_voltage(teacher,aff(row,row['teacher'])) for row in rows];local+=len(t)
        teachers.append((teacher.mask[64:].clone(),teacher.w_syn[:,64:].clone()));initial.append(init);targets.append(t)
    old=[];guarded=[];growth={'detail':[],'duplicate':[]};localv={m:[] for m in ('before','guarded','detail','duplicate')};extra_count=0;old_drift=[]
    for i,(init,t) in enumerate(zip(initial,targets)):
        d=deepcopy(init)
        for _ in range(36):
            for row,y in zip(A,t[:N]):train_branch(d,aff(row,row['base_m']),y,eta=.02);local+=1
        w=d.w_syn.clone();mask=d.mask.clone();old.append((mask[64:].clone(),w[:,64:].clone()))
        localv['before'].append([float((measured_voltage(d,aff(row,row['base_m']))-y).square().mean()) for row,y in zip(held,t[N+M:])]);local+=len(held)
        guard=chart_guard(d,[aff(row,row['base_m']) for row in A],[c for c in owner.charts if c.goal!='standing'],lambda c,z:transform(c.goal,z),amplitude=2.)
        for _ in range(36):
            for row,y in zip(B,t[N:N+M]):guard.step(d,aff(row,row['base_m']),y,eta=.02);local+=1
        guarded.append((d.mask[64:].clone(),d.w_syn[:,64:].clone()));old_drift.append(guard.drift(d,w))
        localv['guarded'].append([float((measured_voltage(d,aff(row,row['base_m']))-y).square().mean()) for row,y in zip(held,t[N+M:])]);local+=len(held)
        for mode in growth:
            base_tree=deepcopy(init);base_tree.w_syn=w.clone();base_tree.mask=mask.clone();d2=grow_native(base_tree,seed+112231+i)
            for _ in range(36):
                for row,y in zip(B,t[N:N+M]):train_extra(d2,aff_extra(row,mode),y,eta=.02);local+=1
            assert torch.equal(d2.w_syn[:,:320],w) and torch.equal(d2.mask[:320],mask)
            extra=(d2.mask[320:].clone(),d2.w_syn[:,320:].clone());growth[mode].append(extra);extra_count+=int(torch.count_nonzero(extra[1]))
            scores=[]
            for row,y in zip(held,t[N+M:]):
                x=aff_extra(row,mode) if row['chart'][1]=='standing' else torch.cat((aff(row,row['base_m']),torch.zeros(1,256)),dim=1)
                # For old local voltage measure the exact narrow branch.
                tree=d2 if row['chart'][1]=='standing' else base_tree
                if tree is base_tree:x=x[:,:320].contiguous()
                scores.append(float((measured_voltage(tree,x)-y).square().mean()));local+=1
            localv[mode].append(scores)
    ticks=16
    def collect(row,mode):
        nonlocal physical
        restore()
        state=teachers if mode=='teacher' else guarded if mode=='guarded' else old;z=row['teacher'] if mode=='teacher' else row['base_m']
        for i,c in enumerate(columns):
            kw=dict(seed=seed+112031+i,gain=gain(z),pretrained=state[i]);field=torch.as_tensor(z,dtype=c.dendrite.w_syn.dtype)
            if mode in growth:
                ev=torch.as_tensor(extra_vec(row,mode),dtype=field.dtype) if row['chart'][1]=='standing' else None
                c.dendrite=LayeredDendrite(c.dendrite,field,**kw,extra=ev,extra_gain=dg(row) if ev is not None else 1.,extra_seed=seed+112231+i,extra_pretrained=growth[mode][i])
            else:c.dendrite=WidenedDendrite(c.dendrite,field,**kw)
        theta=[pin(c.dendrite.w_syn) for c in columns];s=[];m=[];v=[];x=torch.as_tensor(row['cue'],dtype=core.moe_cortex.w_router.dtype)
        for _ in range(ticks):
            q=core._single_tick_cortical_step(x,hippocampal_learning_override=False);s.append(q.zone_spikes.detach().float().cpu().contiguous().numpy().reshape(-1).copy());m.append(q.mesh_activity.detach().float().cpu().contiguous().numpy().reshape(-1).copy());v.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        assert theta==[pin(c.dendrite.w_syn) for c in columns];physical+=ticks;return tuple(np.stack(t) for t in (s,m,v))
    try:
        truth=[collect(r,'teacher') for r in held];first=[collect(r,'before') for r in held];results={}
        for mode in ('before','guarded','detail','duplicate'):
            out=first if mode=='before' else [collect(r,mode) for r in held];ms={}
            for name,ix in (('old',list(range(len(Ah)))),('new',list(range(len(Ah),len(held))))):
                ss=np.stack([out[j][0] for j in ix]);mm=np.stack([out[j][1] for j in ix]);vv=np.stack([out[j][2] for j in ix]);ts=np.stack([truth[j][0] for j in ix]);tm=np.stack([truth[j][1] for j in ix]);tv=np.stack([truth[j][2] for j in ix])
                ms[name]=dict(spike_hamming=float(np.mean(ss!=ts)),mesh_mse=float(np.mean((mm-tm)**2)),branch_mse=float(np.mean((vv-tv)**2)),local_voltage_mse=float(np.mean(np.asarray(localv[mode])[:,ix])))
            results[mode]=dict(metrics=ms,old_spikes_exact=sum(np.array_equal(a[0],b[0]) for a,b in zip(first[:len(Ah)],out[:len(Ah)])),old_mesh_exact=sum(np.array_equal(a[1],b[1]) for a,b in zip(first[:len(Ah)],out[:len(Ah)])),old_voltage_exact=sum(np.array_equal(a[2],b[2]) for a,b in zip(first[:len(Ah)],out[:len(Ah)])))
        return dict(seed=seed,qualified=True,counts=counts,held_eval=[len(Ah),len(Bh)],physical_ticks=physical,local_branch_ticks=local,warm_ticks=64,warm_spikes=warm_spikes,detail_scale=detail_scale,extra_nonzero=extra_count,protected_base_drift=max(old_drift),stale_receipt_refused=True,rollback_exact=True,results=results)
    finally:restore()

if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);ev,users=load(a.assets/'hapt'/'hapt.zip');out=[]
    for seed in (86101,107101):
        torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
        tr,te,info=patterns(seed,256,'strict',ev,users,Native(a.assets,seed));core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:rr=run(core,seed,tr,te,info);out.append(rr);print(rr,flush=True)
        finally:core.close()
    a.out.write_text(json.dumps(dict(scope='same-source independently qualified 512 resolution residual appended to 256 base, exact dormant native path and extra-only credit',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=out),indent=2,sort_keys=True)+'\n')
