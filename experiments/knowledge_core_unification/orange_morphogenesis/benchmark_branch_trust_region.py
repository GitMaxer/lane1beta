"""M102 bounded source-scoped branch-local plasticity under sequential physical learning.
Matched random subspace, replay and frozen controls. Actual held HAPT
physical receiver, same teacher for all arms, no class/output targets.
"""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from copy import deepcopy
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_scope_operator import Native,ASSETS
from .receipt_goal_patterns import patterns
from .local_dendritic_intervention import Receiver,interaction,pin
from .branch_local_credit import measured_voltage,train_branch
from .branch_subspace_guard import BranchGuard
from .branch_trust_region import BranchTrustRegion

def run(seed,width,ev,users,n):
    tr,te,info=patterns(seed,width,'strict',ev,users,n)
    # Admitted source route, not held outcome label, assigns old/new domains.
    o=info['owner'];r=info['registry'];inv=dict(r.rows)
    def domain(row):
        return next(c.goal for c in o.charts if set(inv[g] for g in c.groups)<=set(row['receipt'].proof))
    A=[x for x in tr if domain(x)!='standing'];B=[x for x in tr if domain(x)=='standing']
    Ah=[x for x in te if domain(x)!='standing'];Bh=[x for x in te if domain(x)=='standing']
    if min(map(len,(A,B,Ah,Bh)))<2:return dict(seed=seed,width=width,qualified=False,counts=list(map(len,(A,B,Ah,Bh))))
    rngseed=seed+101000
    teacher=Receiver(width,rngseed);t=teacher.trees[1];t.w_syn[:,64:]=torch.randn(t.w_syn[:,64:].shape,generator=torch.Generator().manual_seed(rngseed+330019))*(.9/(width/t.k)**.5)*(torch.arange(t.k)[:,None]==t.mask[64:][None,:])
    scale=float(np.quantile([np.linalg.norm(r['teacher']) for r in tr],.90))
    def aff(row,key):return torch.from_numpy((12.*interaction(row['cue'],row[key],field_scale=scale)).astype(np.float32))[None,:]
    rows=A+B+Ah+Bh;xs=[aff(row,'bound') for row in rows];targets=[measured_voltage(t,aff(row,'teacher')) for row in rows];N=len(A);M=len(B)
    physical=0;local=len(rows);ticks=16
    truth=[]
    for row in Ah+Bh:truth.append(teacher.episode(row['cue'],row['teacher'],ticks=ticks,field_scale=scale));physical+=ticks
    receiver=Receiver(width,rngseed);tree=receiver.trees[1]
    fixed=tree.w_syn[:,:64].clone()
    for _ in range(18):
        for x,y in zip(xs[:N],targets[:N]):train_branch(tree,x,y,eta=.005);local+=1
    base=tree.w_syn.clone()
    def metric(rec,inds,targets0,truth0,rows0):
        nonlocal physical,local
        v=[measured_voltage(rec.trees[1],xs[i]) for i in inds];local+=len(v)
        pred=[rec.episode(row['cue'],row['bound'],ticks=ticks,field_scale=scale) for row in rows0];physical+=ticks*len(pred)
        return dict(spike_digest=sha256(np.stack([z['spikes'] for z in pred]).tobytes()).hexdigest(),mesh_digest=sha256(np.stack([z['mesh'] for z in pred]).tobytes()).hexdigest(),voltage_mse=float(np.mean([float((a-b).square().mean()) for a,b in zip(v,targets0)])),spike_hamming=float(np.mean(np.stack([z['spikes'] for z in pred])!=np.stack([z['spikes'] for z in truth0]))),mesh_mse=float(np.mean((np.stack([z['mesh'] for z in pred])-np.stack([z['mesh'] for z in truth0]))**2)))
    ia=list(range(N+M,N+M+len(Ah)));ib=list(range(N+M+len(Ah),len(rows)))
    results={}
    for mode in ('frozen','unprotected','replay','r0','r02','r05','r10','r20'):
        rec=Receiver(width,rngseed);t=rec.trees[1];t.w_syn=base.clone();radius={'r0':0.,'r02':.02,'r05':.05,'r10':.1,'r20':.2}.get(mode);guard=BranchGuard(t,xs[:N]) if radius is None else BranchTrustRegion(t,xs[:N],radius);rank=guard.ranks()
        writes=0;max_drift=0.
        if mode!='frozen':
            for epoch in range(18):
                for i in range(N,N+M):
                    if radius is not None:_,u,err=guard.step(t,xs[i],targets[i],eta=.005);writes+=u
                    elif mode=='replay':
                        _,u=train_branch(t,xs[i],targets[i],eta=.0025);writes+=u;local+=1
                        j=((i-N)+epoch*M)%N;_,u=train_branch(t,xs[j],targets[j],eta=.0025);writes+=u
                    else:_,u=train_branch(t,xs[i],targets[i],eta=.005);writes+=u
                    local+=1
                max_drift=max(max_drift,guard.drift(t,base))
        assert torch.equal(t.w_syn[:,:64],fixed)
        results[mode]=dict(old=metric(rec,ia,[targets[i] for i in ia],truth[:len(Ah)],Ah),new=metric(rec,ib,[targets[i] for i in ib],truth[len(Ah):],Bh),old_train_drive_max=max_drift,writes=writes,ranks=rank,radius=radius)
    assert n.initial==n.pins();return dict(seed=seed,width=width,qualified=True,counts=list(map(len,(A,B,Ah,Bh))),physical_ticks=physical,local_branch_ticks=local,results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);ev,users=load(a.assets/'hapt'/'hapt.zip');out=[]
    for seed,width in ((86101,256),(86111,512),(98101,256),(98111,512)):
        r=run(seed,width,ev,users,Native(a.assets,seed));out.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='predeclared bounded branch-specific physical drive trust-region ablation, sequential learning, no held choice, real HAPT source cue, fixed teacher receiver',source='https://doi.org/10.24432/C54G7M',method_source='https://doi.org/10.1016/j.neuron.2026.07.028',archive_sha=HAPT_SHA,assets=ASSETS,panels=out),indent=2,sort_keys=True)+'\n')
