"""M116 native warm full Flat: constrained inverse-physics credit.
Same independently measured teacher, same 64D cue, same rich dimensions,
local branch voltage credit and exact old-drive guard. No Mesh readout.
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
from .charted_field_binding import prepare,bind
from .local_dendritic_intervention import unit,pin
from .branch_local_credit import measured_voltage,train_branch
from .branch_subspace_guard import BranchGuard
from .benchmark_learned_flat import expanded
from .widened_dendrite import WidenedDendrite
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,width,tr,te,info):
    owner,registry=info['owner'],info['registry'];op=owner.digest();rp=registry.digest();kw=dict(expected_owner=op,expected_registry=rp)
    plan=prepare(owner,registry,**kw,namespace=seed);pp=plan.digest()
    for row in tr+te:
        b=bind(plan,owner,registry,row['receipt'],row['raw'],row['cue'],**kw,expected_plan=pp,expected_receipt=row['receipt'].digest());assert b is not None
        row['chart']=b.chart;row['chart_m']=np.asarray(b.field)
        for mode,key in (('global','all'),('goal','goal:'+b.chart[1])):
            rand=np.random.default_rng(int.from_bytes(sha256(f'{seed}:{key}'.encode()).digest()[:8],'little'));row[mode+'_m']=np.asarray(row['bound'])[rand.permutation(width)]*rand.choice((-1.,1.),size=width)
        row['raw_m']=np.asarray(row['bound'])
    A=[x for x in tr if x['chart'][1]!='standing'];B=[x for x in tr if x['chart'][1]=='standing'];Ah=[x for x in te if x['chart'][1]!='standing'];Bh=[x for x in te if x['chart'][1]=='standing'];counts=list(map(len,(A,B,Ah,Bh)))
    if min(counts)<2:return dict(seed=seed,width=width,qualified=False,counts=counts)
    # First four per admitted held cohort, fixed before examining activity.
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
    scale=float(np.quantile([np.linalg.norm(r['teacher']) for r in train],.90))
    def gain(x):return max(1e-8,2.*min(np.linalg.norm(x)/max(scale,1e-12),1.))
    def aff(row,z):return torch.from_numpy(np.concatenate((row['cue'],gain(z)*unit(z)*np.linalg.norm(row['cue']))).astype(np.float32))[None,:]
    teachers=[];initial=[];targets=[];local=0;physical=0
    for i,d in enumerate(stock):
        init=expanded(d,width,seed+105031+i);teacher=deepcopy(init);g=torch.Generator().manual_seed(seed+105131+i);teacher.w_syn[:,64:]=torch.randn(teacher.w_syn[:,64:].shape,generator=g)*(.9/(width/teacher.k)**.5)*(torch.arange(teacher.k)[:,None]==teacher.mask[64:][None,:])
        t=[measured_voltage(teacher,aff(row,row['teacher'])) for row in rows];local+=len(t)
        teachers.append((teacher.mask[64:].clone(),teacher.w_syn[:,64:].clone()));initial.append(init);targets.append(t)
    ticks=16
    def collect(row,z,states):
        nonlocal physical
        restore()
        for i,c in enumerate(columns):c.dendrite=WidenedDendrite(c.dendrite,torch.as_tensor(z,dtype=c.dendrite.w_syn.dtype),seed=seed+105031+i,gain=gain(z),pretrained=states[i])
        theta=[pin(c.dendrite.w_syn) for c in columns];s=[];m=[];v=[];x=torch.as_tensor(row['cue'],dtype=core.moe_cortex.w_router.dtype)
        for _ in range(ticks):
            q=core._single_tick_cortical_step(x,hippocampal_learning_override=False)
            s.append(q.zone_spikes.detach().float().cpu().contiguous().numpy().reshape(-1).copy());m.append(q.mesh_activity.detach().float().cpu().contiguous().numpy().reshape(-1).copy());v.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        assert theta==[pin(c.dendrite.w_syn) for c in columns]
        physical+=ticks;return tuple(np.stack(t) for t in (s,m,v))
    try:
        truth=[collect(row,row['teacher'],teachers) for row in held];result={}
        arms=(('raw','compact'),('raw','solve'),('chart','solve'),('chart','grouped'),('goal','compact'),('goal','solve'))
        for arm,policy in arms:
            zs=[row[arm+'_m'] for row in rows];xs=[aff(row,z) for row,z in zip(rows,zs)];before=[];after=[];drift=[];rank=[];null=[];vm0=[];vm1=[];fits=[]
            for init,t in zip(initial,targets):
                d=deepcopy(init);fixed=d.w_syn[:,:64].clone()
                for _ in range(36):
                    for x,y in zip(xs[:N],t[:N]):train_branch(d,x,y,eta=.02);local+=1
                w=d.w_syn.clone();before.append((d.mask[64:].clone(),w[:,64:].clone()))
                vm0.append([float((measured_voltage(d,x)-y).square().mean()) for x,y in zip(xs[N+M:],t[N+M:])]);local+=len(held)
                from .compact_chart_guard import compact_chart_guard
                from .protected_branch_solve import fit_protected_branch
                from .grouped_physical_solve import fit_grouped_branch
                def enc(c,x):
                    if arm=='raw':return x
                    if arm=='chart':return next(m for m in plan.maps if (m.state,m.goal)==(c.state,c.goal)).encode(x)
                    rand=np.random.default_rng(int.from_bytes(sha256(f'{seed}:goal:{c.goal}'.encode()).digest()[:8],'little'));return x[rand.permutation(width)]*rand.choice((-1.,1.),size=width)
                guard=compact_chart_guard(d,xs[:N],[c for c in owner.charts if c.goal!='standing'],enc,source_pin=pp,amplitude=2.)
                rank.append(guard.ranks())
                for x in xs[N:N+M]:
                    a=b=0.
                    for ix,_,basis,_,_ in guard.parts:
                        v=x[0,ix].double();z=v-basis.T@(basis@v);a+=float(z@z);b+=float(v@v)
                    null.append(a/max(b,1e-12))
                if policy=='compact':
                    for _ in range(36):
                        for i in range(N,N+M):guard.step(d,xs[i],t[i],eta=.02,expected_source=pp);local+=1
                elif policy=='solve':
                    fit=fit_protected_branch(d,xs[N:N+M],t[N:N+M],guard,expected_source=pp);local+=fit['local_evals'];fits.append(fit)
                else:
                    fit=fit_grouped_branch(d,xs[N:N+M],t[N:N+M],[q['subject'] for q in B],guard,expected_source=pp);local+=fit['local_evals'];fits.append(fit)
                vm1.append([float((measured_voltage(d,x)-y).square().mean()) for x,y in zip(xs[N+M:],t[N+M:])]);local+=len(held)
                drift.append(guard.bound(d));assert torch.equal(d.w_syn[:,:64],fixed);after.append((d.mask[64:].clone(),d.w_syn[:,64:].clone()))
            first=[collect(r,z,before) for r,z in zip(held,zs[N+M:])];second=[collect(r,z,after) for r,z in zip(held,zs[N+M:])]
            def metrics(pred,vm):
                out={}
                for name,ix in (('old',list(range(len(Ah)))),('new',list(range(len(Ah),len(held))))):
                    s=np.stack([pred[i][0] for i in ix]);m=np.stack([pred[i][1] for i in ix]);v=np.stack([pred[i][2] for i in ix]);ts=np.stack([truth[i][0] for i in ix]);tm=np.stack([truth[i][1] for i in ix]);tv=np.stack([truth[i][2] for i in ix])
                    out[name]=dict(spike_hamming=float(np.mean(s!=ts)),mesh_mse=float(np.mean((m-tm)**2)),branch_mse=float(np.mean((v-tv)**2)),local_voltage_mse=float(np.mean(np.asarray(vm)[:,ix])))
                return out
            result[arm+"_"+policy]=dict(before=metrics(first,vm0),after=metrics(second,vm1),old_spikes_exact=sum(np.array_equal(a[0],b[0]) for a,b in zip(first[:len(Ah)],second[:len(Ah)])),old_mesh_exact=sum(np.array_equal(a[1],b[1]) for a,b in zip(first[:len(Ah)],second[:len(Ah)])),certificate=max(drift),fits=fits,new_null_energy=float(np.mean(null)),ranks=rank)
        return dict(seed=seed,width=width,qualified=True,counts=counts,held_eval=[len(Ah),len(Bh)],physical_ticks=physical,local_branch_ticks=local,warm_ticks=64,warm_spikes=warm_spikes,rollback_exact=True,results=result)
    finally:restore()
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);ev,users=load(a.assets/'hapt'/'hapt.zip');out=[]
    for seed,width in ((86101,256),(107101,256)):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);native=Native(a.assets,seed);tr,te,info=patterns(seed,width,'strict',ev,users,native)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:r=run(core,seed,width,tr,te,info);out.append(r);print(r,flush=True)
        finally:core.close()
    a.out.write_text(json.dumps(dict(scope='actual warm full Flat constrained native inverse branch credit, same source local voltage teacher, no output readout',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=out),indent=2,sort_keys=True)+'\n')
