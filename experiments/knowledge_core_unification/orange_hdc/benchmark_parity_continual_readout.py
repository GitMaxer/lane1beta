"""Shared multiclass readout synthetic sequential task contrast under typed parity."""
import argparse,json,math,hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from native_flat_scope import require,t_sha
from audit_onset_transition_jacobian import basis
from benchmark_onset_factorial import examples,accuracy
from benchmark_onset_parity_capacity import clustered,features
MODES=('untyped','operation_MAP','MAP_train_guard','parity_route')
def encode(M,inputs,op,mode,mask):
    f=features(inputs@M,128)
    if mode=='parity_route':
        if op=='invariant':out=torch.cat((torch.zeros_like(f[:,:128]),F.normalize(f[:,128:],dim=1)),dim=1)
        elif op=='oriented':out=torch.cat((F.normalize(f[:,:128],dim=1),torch.zeros_like(f[:,128:])),dim=1)
        else:raise ValueError('unqualified operation')
        return out
    if mode in ('operation_MAP','MAP_train_guard'):
        return f if op=='invariant'else f*mask
    return f
def teach(W,features,labels,order,projection=None):
    updates=0;blocked=0;norm=0.
    for i in order:
        f=features[i];y=int(labels[i]);s=f@W;s[y]=-torch.inf;r=int(s.argmax());margin=float(f@W[:,y]-s[r])
        if margin>=.1:continue
        d=f if projection is None else f-projection@(projection.T@f)
        n=float(d.norm())
        if n<1e-8:blocked+=1;continue
        d=d/n*.08;W[:,y]+=d;W[:,r]-=d;updates+=1;norm+=float(d.norm())*math.sqrt(2)
    return dict(updates=updates,blocked=blocked,applied_matrix_norm_sum=norm)
def case(M,N,rho,seed):
    g=torch.Generator().manual_seed(seed);p=clustered(N,rho,g,M.dtype);train,ia,ib=examples(p,2,.15,g);test,ta,tb=examples(p,3,.45,g)
    mask=(torch.randint(0,2,(256,),generator=g,dtype=torch.int64)*2-1).to(M.dtype)
    orders=[torch.randperm(len(train),generator=g).tolist()for _ in range(8)]
    out={}
    for mode in MODES:
        fa=encode(M,train,'invariant',mode,mask);fb=encode(M,train,'oriented',mode,mask)
        ha=encode(M,test,'invariant',mode,mask);hb=encode(M,test,'oriented',mode,mask)
        W=torch.zeros((256,3*N),dtype=M.dtype)
        sa=[teach(W,fa,ia,o)for o in orders[:4]]
        a0=ha@W;train0=fa@W;prior=(a0.argmax(dim=1)==ta)&((a0.topk(2).values[:,0]-a0.topk(2).values[:,1])>1e-8)
        row_even=W[128:].clone()
        proj=None;rank=None
        if mode=='MAP_train_guard':
            _,s,Vh=torch.linalg.svd(fa,full_matrices=False);rank=int((s>1e-10).sum());proj=Vh[:rank].T.contiguous()
        sb=[teach(W,fb,ib+N,o,proj)for o in orders[4:]]
        a1=ha@W;train1=fa@W;b1=hb@W
        ac=accuracy(a0,ta);af=accuracy(a1,ta);bc=accuracy(b1,tb+N)
        new=(a1.argmax(dim=1)==ta)&((a1.topk(2).values[:,0]-a1.topk(2).values[:,1])>1e-8)
        exact=t_sha(a0)==t_sha(a1);even_exact=t_sha(row_even)==t_sha(W[128:])
        if mode=='parity_route':require(exact and even_exact,'disjoint parity held A scores and even W bytes exact')
        out[mode]=dict(A_before=ac,A_after=af,B_after=bc,A_retained=int((prior&new).sum()),previous_A=int(prior.sum()),held_A_exact=exact,even_rows_exact=even_exact,train_A_max_abs_drift=float((train0-train1).abs().max()),held_A_max_abs_drift=float((a0-a1).abs().max()),A_training=sa,B_training=sb,rank=rank)
    return dict(seed=seed,N=N,rho=rho,modes=out)
def run(prior,assets,tmp):
    old=json.loads(prior.read_bytes());M=basis(22201,(4,256),assets,tmp)[:64].double();require(t_sha(M)==old['results']['native_22201']['basis_sha'],'actual source native basis exact')
    matrices={'native_22201':M,'gaussian_22501':torch.randn(64,256,generator=torch.Generator().manual_seed(22501),dtype=torch.float64)}
    result={}
    for name,M in matrices.items():
        rows=[]
        for seed in (22511,22513):
            for N in (64,128):
                for rho in (.9,.97):rows.append(case(M,N,rho,seed))
        result[name]=dict(basis_sha=t_sha(M),rows=rows)
    return dict(status='complete',shared_vocab='3N',result=result,no_native_return=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('prior',type=Path);p.add_argument('assets',type=Path);p.add_argument('tmp',type=Path);a=p.parse_args();torch.set_num_threads(1);a.out.write_text(json.dumps(run(a.prior,a.assets,a.tmp),indent=2)+'\n')
