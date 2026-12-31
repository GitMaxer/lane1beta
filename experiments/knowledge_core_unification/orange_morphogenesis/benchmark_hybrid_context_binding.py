"""M107 partial compositional HDC isometry and actual branch-local continual credit.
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

def run(seed,width,ev,users,n):
    tr,te,info=patterns(seed,width,'strict',ev,users,n);o=info['owner'];inv=dict(info['registry'].rows)
    def chart(row):return next((c.state,c.goal) for c in o.charts if set(inv[g] for g in c.groups)<=set(row['receipt'].proof))
    A=[x for x in tr if chart(x)[1]!='standing'];B=[x for x in tr if chart(x)[1]=='standing'];Ah=[x for x in te if chart(x)[1]!='standing'];Bh=[x for x in te if chart(x)[1]=='standing'];counts=list(map(len,(A,B,Ah,Bh)))
    if min(counts)<2:return dict(seed=seed,width=width,qualified=False,counts=counts)
    rows=A+B+Ah+Bh;N=len(A);M=len(B);rngseed=seed+101000
    teacher=Receiver(width,rngseed);t=teacher.trees[1];t.w_syn[:,64:]=torch.randn(t.w_syn[:,64:].shape,generator=torch.Generator().manual_seed(rngseed+330019))*(.9/(width/t.k)**.5)*(torch.arange(t.k)[:,None]==t.mask[64:][None,:])
    scale=float(np.quantile([np.linalg.norm(r['teacher']) for r in tr],.90));ticks=16;physical=0;local=0
    def aff(row,z):return torch.from_numpy((12.*interaction(row['cue'],z,field_scale=scale)).astype(np.float32))[None,:]
    targets=[measured_voltage(t,aff(row,row['teacher'])) for row in rows];local+=len(rows)
    truth=[]
    for row in Ah+Bh:truth.append(teacher.episode(row['cue'],row['teacher'],ticks=ticks,field_scale=scale));physical+=ticks
    results={}
    for mode in ('raw','chart','hybrid25','hybrid50','hybrid75','composed100','composed50'):
        def encode(row):
            a,b=chart(row);z=np.asarray(row['bound'])
            if mode=='raw':return z
            def rng(key):return np.random.default_rng(int.from_bytes(sha256(f'{seed}:{key}'.encode()).digest()[:8],'little'))
            if mode=='chart':
                rand=rng('directed:'+a+':'+b);v=z[rand.permutation(width)]*rand.choice((-1.,1.),size=width)
            else:
                fraction={'hybrid25':.25,'hybrid50':.5,'hybrid75':.75,'composed100':1.,'composed50':.5}[mode]
                # Shared coordinates selected once, before any source/held
                # observations; exactly invertible private isometry.
                ix=np.sort(rng('fixed-private-layout').permutation(width)[:int(width*fraction)])
                v=z.copy();x=z[ix]
                if mode.startswith('composed'):
                    for key in ('state-role:'+a,'goal-role:'+b):
                        rand=rng(key);x=x[rand.permutation(len(ix))]*rand.choice((-1.,1.),size=len(ix))
                else:
                    rand=rng('directed:'+a+':'+b);x=x[rand.permutation(len(ix))]*rand.choice((-1.,1.),size=len(ix))
                v[ix]=x
            assert abs(float(v@v-z@z))<1e-10
            return v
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
        guard=BranchGuard(t,xs[:N]);null_energy=[]
        for x in xs[N:N+M]:
            a=b=0.
            for ix,_,basis in guard.parts:
                v=x[0,ix].double();d=v-basis.T@(basis@v);a+=float(d@d);b+=float(v@v)
            null_energy.append(a/max(b,1e-12))
        for _ in range(18):
            for i in range(N,N+M):guard.step(t,xs[i],targets[i],eta=.005);local+=1
        assert torch.equal(t.w_syn[:,:64],fixed)
        after=dict(old=metric(rec,ia,truth[:len(Ah)]),new=metric(rec,ib,truth[len(Ah):]))
        results[mode]=dict(before=before,after=after,old_train_drive_max=guard.drift(t,base),new_null_energy=float(np.mean(null_energy)),old_spikes_exact=after['old']['spike_digest']==before['old']['spike_digest'],old_mesh_exact=after['old']['mesh_digest']==before['old']['mesh_digest'])
    return dict(seed=seed,width=width,qualified=True,counts=counts,physical_ticks=physical,local_branch_ticks=local,results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);ev,users=load(a.assets/'hapt'/'hapt.zip');out=[]
    for seed,width in ((86101,256),(86111,512),(98101,256),(98111,512),(107101,256),(107111,512)):
        r=run(seed,width,ev,users,Native(a.assets,seed));out.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='partial shared/private isometry and state-goal compositional binding, branch-local null-space credit, no held selection, real HAPT; same physical teacher and budget',source='https://doi.org/10.24432/C54G7M',method_source='https://doi.org/10.1016/j.neuron.2026.07.028',archive_sha=HAPT_SHA,assets=ASSETS,panels=out),indent=2,sort_keys=True)+'\n')
