"""Fixed feature budget capacity under clustered paired antipodal harder association."""
import argparse,json,math
from pathlib import Path
import torch
import torch.nn.functional as F
from native_flat_scope import require,t_sha
from audit_onset_transition_jacobian import basis
from benchmark_onset_factorial import examples,accuracy
WIDTHS=(0,64,128,192,256)
def features(z,width):
    n=lambda v:F.normalize(v,dim=-1)
    if width==256:return n(z)
    e=z[...,width:].square();e=n(e-e.mean(-1,keepdim=True))
    if width==0:return e
    o=n(z[...,:width]);return torch.cat((o,e),dim=-1)/math.sqrt(2)
def clustered(N,rho,g,dtype):
    center=F.normalize(torch.randn(N//8,64,generator=g,dtype=dtype),dim=1).repeat_interleave(8,dim=0)
    v=torch.randn(N,64,generator=g,dtype=dtype);v=F.normalize(v-center*(v*center).sum(1,keepdim=True),dim=1)
    p=rho*center+math.sqrt(1-rho*rho)*v
    require(float(((p*center).sum(1)-rho).abs().max())<1e-10,'fixed cluster geometry')
    return p
def run_case(M,seed,N,rho,reps):
    g=torch.Generator().manual_seed(seed);p=clustered(N,rho,g,M.dtype);perm=torch.randperm(256,generator=g);M=M[:,perm]
    train,inv,ori=examples(p,reps,.15,g);y=torch.cat((F.one_hot(inv,N),F.one_hot(ori,2*N)),dim=1).to(M.dtype)
    z=train@M;ws={}
    for width in WIDTHS:
        f=features(z,width);ws[width]=torch.linalg.solve(f.T@f+.1*torch.eye(256,dtype=M.dtype),f.T@y)
    rows=[]
    for noise in (.15,.45,.9):
        test,ti,to=examples(p,3,noise,g);z=test@M
        for width in WIDTHS:
            f=features(z,width);s=f@ws[width]
            rows.append(dict(seed=seed,N=N,rho=rho,train_pairs=reps,noise=noise,odd_width=width,even_width=256-width,invariant=accuracy(s[:,:N],ti),oriented=accuracy(s[:,N:],to),pair_cos_mean=float((f[::2]*f[1::2]).sum(1).mean())))
    return rows
def run(prior,assets,tmp):
    old=json.loads(prior.read_bytes());result={}
    for s in (22201,22203):
        M=basis(s,(4,256),assets,tmp)[:64].double();require(t_sha(M)==old['results'][f'native_{s}']['basis_sha'],'actual initialized original native basis exact')
        rows=[]
        for seed in (22411,22413):
            for N in (64,256,512):
                for rho in (.9,.97):
                    for reps in (1,2):rows.extend(run_case(M,seed,N,rho,reps))
        result[f'native_{s}']=dict(basis_sha=t_sha(M),rows=rows)
    return dict(status='complete',source_contract='same exact native HDC222 bases',results=result,no_native_return=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('prior',type=Path);p.add_argument('assets',type=Path);p.add_argument('tmp',type=Path);a=p.parse_args();torch.set_num_threads(1);a.out.write_text(json.dumps(run(a.prior,a.assets,a.tmp),indent=2)+'\n')
