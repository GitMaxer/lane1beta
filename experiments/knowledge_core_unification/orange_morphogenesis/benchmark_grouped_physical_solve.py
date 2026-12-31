"""M114 grouped held-TRAIN inverse-physics selection and actual branch-local continual credit.
Receipt-resolved chart chooses a deterministic signed permutation; no
extra dimensions, targets or output controls. Same teacher, same physical
budget, shared/global/random-binding controls. Known source chart is
externally qualified; no claim of autonomously learned category.
"""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_scope_operator import Native,ASSETS
from .receipt_goal_patterns import patterns
from .local_dendritic_intervention import Receiver,interaction
from .branch_local_credit import measured_voltage,train_branch
from .branch_subspace_guard import BranchGuard
from .chart_span_guard import chart_guard,span_inputs
from .compact_chart_guard import compact_chart_guard
from .protected_branch_solve import fit_protected_branch
from .grouped_physical_solve import fit_grouped_branch
import time

def run(seed,width,ev,users,n):
    tr,te,info=patterns(seed,width,'strict',ev,users,n);o=info['owner'];inv=dict(info['registry'].rows)
    def chart(row):return next((c.state,c.goal) for c in o.charts if set(inv[g] for g in c.groups)<=set(row['receipt'].proof))
    A=[x for x in tr if chart(x)[1]!='standing'];B=[x for x in tr if chart(x)[1]=='standing'];Ah=[x for x in te if chart(x)[1]!='standing'];Bh=[x for x in te if chart(x)[1]=='standing'];counts=list(map(len,(A,B,Ah,Bh)))
    if min(counts)<2 or len(set(r['subject'] for r in B))<2:return dict(seed=seed,width=width,qualified=False,counts=counts)
    rows=A+B+Ah+Bh;N=len(A);M=len(B);rngseed=seed+101000
    teacher=Receiver(width,rngseed);t=teacher.trees[1];t.w_syn[:,64:]=torch.randn(t.w_syn[:,64:].shape,generator=torch.Generator().manual_seed(rngseed+330019))*(.9/(width/t.k)**.5)*(torch.arange(t.k)[:,None]==t.mask[64:][None,:])
    scale=float(np.quantile([np.linalg.norm(r['teacher']) for r in tr],.90));ticks=16;physical=0;local=0
    def aff(row,z):return torch.from_numpy((12.*interaction(row['cue'],z,field_scale=scale)).astype(np.float32))[None,:]
    targets=[measured_voltage(t,aff(row,row['teacher'])) for row in rows];local+=len(rows)
    truth=[]
    for row in Ah+Bh:truth.append(teacher.episode(row['cue'],row['teacher'],ticks=ticks,field_scale=scale));physical+=ticks
    results={}
    for mode in ('raw_compact','raw_solve','raw_grouped','chart_compact','chart_solve','chart_grouped','goal_compact','goal_solve','goal_grouped'):
        kind,policy=mode.split('_')
        def transform(a,b,z):
            if kind=='raw':return z
            key='directed:'+a+':'+b if kind=='chart' else 'goal:'+b
            rand=np.random.default_rng(int.from_bytes(sha256(f'{seed}:{key}'.encode()).digest()[:8],'little'))
            v=z[rand.permutation(width)]*rand.choice((-1.,1.),size=width)
            assert abs(float(v@v-z@z))<1e-10
            return v
        def encode(row):
            a,b=chart(row);return transform(a,b,np.asarray(row['bound']))
        zs=[encode(r) for r in rows];xs=[aff(r,z) for r,z in zip(rows,zs)];rec=Receiver(width,rngseed);t=rec.trees[1];fixed=t.w_syn[:,:64].clone()
        for _ in range(18):
            for x,y in zip(xs[:N],targets[:N]):train_branch(t,x,y,eta=.005);local+=1
        base=t.w_syn.clone()
        def metric(rec,inds,truth0):
            nonlocal physical,local
            v=[measured_voltage(rec.trees[1],xs[i]) for i in inds];local+=len(v)
            pred=[rec.episode(rows[i]['cue'],zs[i],ticks=ticks,field_scale=scale) for i in inds];physical+=ticks*len(pred)
            s=np.stack([z['spikes'] for z in pred]);m=np.stack([z['mesh'] for z in pred])
            return dict(voltage_mse=float(np.mean([float((a-targets[i]).square().mean()) for a,i in zip(v,inds)])),spike_hamming=float(np.mean(s!=np.stack([z['spikes'] for z in truth0]))),mesh_mse=float(np.mean((m-np.stack([z['mesh'] for z in truth0]))**2)),spike_digest=sha256(s.tobytes()).hexdigest(),mesh_digest=sha256(m.tobytes()).hexdigest())
        ia=list(range(N+M,N+M+len(Ah)));ib=list(range(N+M+len(Ah),len(rows)))
        before=dict(old=metric(rec,ia,truth[:len(Ah)]),new=metric(rec,ib,truth[len(Ah):]))
        charts=[c for c in o.charts if c.goal!="standing"];enc=lambda c,z:transform(c.state,c.goal,z);source_pin=o.digest()
        source_rows=torch.cat(xs[:N]+span_inputs(charts,width,enc)).double()
        start=time.perf_counter()
        guard=compact_chart_guard(t,xs[:N],charts,enc,source_pin=source_pin)
        compile_seconds=time.perf_counter()-start
        def storage_bytes(tensors):
            storages={z.untyped_storage().data_ptr():z.untyped_storage().nbytes() for z in tensors}
            return sum(storages.values())
        if True:
            guard_bytes=storage_bytes([guard.mask]+[z for ix,w,q,_,_ in guard.parts for z in (ix,w,q)])+16*len(guard.parts)
        else:
            guard_bytes=storage_bytes([guard.mask,guard.origin,guard.x]+[z for part in guard.parts for z in part])
        null_energy=[];dur=[];accepted=0
        for x in xs[N:N+M]:
            a=b=0.
            for part in guard.parts:
                ix,_,basis=part[:3];v=x[0,ix].double();d=v-basis.T@(basis@v);a+=float(d@d);b+=float(v@v)
            null_energy.append(a/max(b,1e-12))
        solve=None
        if policy=='grouped':
            start=time.perf_counter();solve=fit_grouped_branch(t,xs[N:N+M],targets[N:N+M],[row['subject'] for row in B],guard,expected_source=source_pin);dur.append(time.perf_counter()-start);local+=solve['local_evals'];accepted=solve['weight_writes']
        elif policy=='solve':
            start=time.perf_counter();solve=fit_protected_branch(t,xs[N:N+M],targets[N:N+M],guard,expected_source=source_pin);dur.append(time.perf_counter()-start);local+=solve['local_evals'];accepted=solve['weight_writes']
        else:
            for _ in range(18):
                for i in range(N,N+M):
                    start=time.perf_counter();ans=guard.step(t,xs[i],targets[i],eta=.005,expected_source=source_pin);dur.append(time.perf_counter()-start);accepted+=ans[1];local+=1
        actual=float((source_rows@(t.w_syn-base).double().T).abs().max())
        assert actual<=guard.bound(t)+1e-12
        drift=float((source_rows@(t.w_syn-base).double().T).abs().max())
        assert torch.equal(t.w_syn[:,:64],fixed)
        after=dict(old=metric(rec,ia,truth[:len(Ah)]),new=metric(rec,ib,truth[len(Ah):]))
        results[mode]=dict(before=before,after=after,old_train_drive_max=drift,certificate=guard.bound(t),solve=solve,total_credit_seconds=sum(dur),guard_bytes=guard_bytes,compile_seconds=compile_seconds,median_step_seconds=float(np.median(dur)),accepted=accepted,ranks=guard.ranks(),new_null_energy=float(np.mean(null_energy)),old_spikes_exact=after['old']['spike_digest']==before['old']['spike_digest'],old_mesh_exact=after['old']['mesh_digest']==before['old']['mesh_digest'])
    return dict(seed=seed,width=width,qualified=True,counts=counts,physical_ticks=physical,local_branch_ticks=local,results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);ev,users=load(a.assets/'hapt'/'hapt.zip');out=[]
    for seed,width in ((86101,256),(86111,512),(98101,256),(98111,512),(107101,256),(107111,512),(114101,256),(114111,512)):
        r=run(seed,width,ev,users,Native(a.assets,seed));out.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='participant-disjoint TRAIN CAL selects local inverse ridge and scale, vs train-only solve and protected SGD, two new seeds, same physical HAPT teacher, real HAPT; same physical teacher and budget',source='https://doi.org/10.24432/C54G7M',method_source='https://doi.org/10.1016/j.neuron.2026.07.028',archive_sha=HAPT_SHA,assets=ASSETS,panels=out),indent=2,sort_keys=True)+'\n')
