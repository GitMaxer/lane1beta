"""Fixed-width polarity×power geometry and paired dual-task association stress."""
import argparse,json,math,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from native_flat_scope import require,t_sha
from audit_onset_transition_jacobian import basis
MODES=('raw_square','absolute_linear','signed_linear','signed_square','centered_square','centered_absolute','mixed_128')
def enc(z):
    n=lambda v:F.normalize(v,dim=-1)
    sq=z.square();ab=z.abs()
    c=lambda v:v-v.mean(-1,keepdim=True)
    return dict(raw_square=n(sq),absolute_linear=n(ab),signed_linear=n(z),signed_square=n(z*ab),centered_square=n(c(sq)),centered_absolute=n(c(ab)),mixed_128=torch.cat((n(z[...,:128]),n(c(sq[...,128:]))),dim=-1)/math.sqrt(2))
def ideal(r):
    a=math.asin(r);q=math.sqrt(max(0,1-r*r));ab=2/math.pi*(q+r*a)
    odd2=2/math.pi*r*q+2/(3*math.pi)*(1+2*r*r)*a
    return dict(raw_square=(1+2*r*r)/3,absolute_linear=ab,signed_linear=r,signed_square=odd2,centered_square=r*r,centered_absolute=(ab-2/math.pi)/(1-2/math.pi),mixed_128=(r+r*r)/2)
def geo(M,seed):
    g=torch.Generator().manual_seed(seed);out=[]
    for r in (-1.,-.9,-.5,0.,.5,.9,1.):
        x=F.normalize(torch.randn(256,64,generator=g,dtype=M.dtype),dim=1);v=torch.randn(256,64,generator=g,dtype=M.dtype);v=F.normalize(v-x*(x*v).sum(1,keepdim=True),dim=1);y=r*x+math.sqrt(max(0.,1-r*r))*v;fx=enc(x@M);fy=enc(y@M)
        for k in MODES:
            f=(fx[k]*fy[k]).sum(1);out.append(dict(seed=seed,rho=r,mode=k,mean=float(f.mean()),std=float(f.std()),p95=float(torch.quantile(f,.95)),theory=ideal(r)[k]))
    return out
def examples(prototypes,nrep,noise,g):
    N,D=prototypes.shape
    x=F.normalize(prototypes[:,None]+noise*torch.randn(N,nrep,D,generator=g,dtype=prototypes.dtype)/math.sqrt(D),dim=-1).reshape(-1,D)
    ids=torch.arange(N).repeat_interleave(nrep)
    xx=torch.stack((x,-x),dim=1).reshape(-1,D)
    return xx,ids.repeat_interleave(2),ids.repeat_interleave(2)*2+torch.arange(2).repeat(len(ids))
def accuracy(score,labels):
    val,idx=score.topk(2,dim=1)
    tied=(val[:,0]-val[:,1])<=1e-8
    return dict(n=len(labels),correct=int(((idx[:,0]==labels)&~tied).sum()),ties=int(tied.sum()),argmax_correct=int((idx[:,0]==labels).sum()),min_margin=float((val[:,0]-val[:,1]).min()))
def task(M,seed,N):
    g=torch.Generator().manual_seed(seed);p=F.normalize(torch.randn(N,64,generator=g,dtype=M.dtype),dim=1)
    train,inv,ori=examples(p,2,.15,g);y=torch.cat((F.one_hot(inv,N),F.one_hot(ori,2*N)),dim=1).to(M.dtype)
    tr=enc(train@M);ws={}
    for k,f in tr.items():
        w=torch.linalg.solve(f.T@f+.1*torch.eye(256,dtype=M.dtype),f.T@y);ws[k]=w
    out=[]
    for noise in (.05,.25,.5):
        test,ti,to=examples(p,5,noise,g)
        zz=enc(test@M)
        for k in MODES:
            f=zz[k];scores=f@ws[k]
            out.append(dict(seed=seed,prototypes=N,noise=noise,mode=k,invariant=accuracy(scores[:,:N],ti),oriented=accuracy(scores[:,N:],to),pair_cos_mean=float((f[::2]*f[1::2]).sum(1).mean()),feature_norm_max_error=float((f.norm(dim=1)-1).abs().max())))
    return out
def run(assets,tmp):
    matrices={}
    for s in (22201,22203):
        native=basis(s,(4,256),assets,tmp)[:64].double();require(native.shape==(64,256),'native onset basis shape');matrices[f'native_{s}']=native
        matrices[f'gaussian_{s}']=torch.randn(64,256,generator=torch.Generator().manual_seed(s),dtype=torch.float64)
    results={}
    for name,M in matrices.items():
        geo_rows=[];tr=[]
        for seed in (22211,22213):
            geo_rows.extend(geo(M,seed))
            for N in (16,64,128):tr.extend(task(M,seed,N))
        results[name]=dict(basis_sha=t_sha(M),geometry=geo_rows,paired_tasks=tr)
    return dict(status='complete',basis_contract='two fresh initialized native bases and two gaussian controls',same_dimension=256,results=results,no_native_learning=True,no_native_return=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('assets',type=Path);p.add_argument('tmp',type=Path);a=p.parse_args();torch.set_num_threads(1);a.out.write_text(json.dumps(run(a.assets,a.tmp),indent=2)+'\n')
