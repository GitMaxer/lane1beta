"""Fixed feature proof: typed shared odd + source-private even correction."""
import argparse,json,math
from pathlib import Path
import torch
import torch.nn.functional as F
from native_flat_scope import require,t_sha
from audit_onset_transition_jacobian import basis
from benchmark_onset_factorial import examples,accuracy
from benchmark_onset_parity_capacity import clustered,features
from benchmark_parity_continual_readout import teach
def route(f,width,op):
    if op=='invariant':return torch.cat((torch.zeros_like(f[:,:width]),F.normalize(f[:,width:],dim=1)),dim=1)
    if op=='oriented':return torch.cat((F.normalize(f[:,:width],dim=1),torch.zeros_like(f[:,width:])),dim=1)
    raise ValueError('unqualified operation')
def col_archive(base,other,start=0):
    # Absolute changed feature-block values, not rounded differences.
    a,b=base[start:],other[start:]
    cc=torch.where((a.view(torch.int64)!=b.view(torch.int64)).any(0))[0]
    return cc,b[:,cc].contiguous()
def case(M,N,rho,seed,width):
    g=torch.Generator().manual_seed(seed);p=clustered(N,rho,g,M.dtype);train,ia,ib=examples(p,2,.15,g);test_sets=[]
    for noise in (.45,.75):
        v,a,b=examples(p,3,noise,g);test_sets.append((noise,features(v@M,width),a,b))
    f=features(train@M,width);fa=route(f,width,'invariant');fb=route(f,width,'oriented')
    mask=(torch.randint(0,2,(256,),generator=g,dtype=torch.int64)*2-1).to(M.dtype)
    orders=[torch.randperm(len(train),generator=g).tolist()for _ in range(8)]
    def W0():
        return torch.zeros((256,3*N),dtype=M.dtype)
    def train_A(fa):
        W=W0();ts=[teach(W,fa,ia,o)for o in orders[:4]];return W,ts
    def train_B(W,fb,guard=None):
        out=W.clone();ts=[teach(out,fb,ib+N,o,guard)for o in orders[4:]];return out,ts
    base0,ma=train_A(f);mbase,mb=train_B(base0,f*mask)
    base,at=train_A(fa)
    odd,bt=train_B(base,fb)
    guard=torch.eye(256,dtype=M.dtype)[:,width:].contiguous()
    frozen,ft=train_B(base,f,guard)
    private,pt=train_B(base,f)
    full_ids,full_vals=col_archive(base,private);full=base.clone();full[:,full_ids]=full_vals
    require(t_sha(full)==t_sha(private),'absolute full private exact reconstruction')
    split=base.clone();split[:width]=private[:width]
    even_ids,even_vals=col_archive(split,private,width)
    reconstructed=split.clone();reconstructed[width:,even_ids]=even_vals
    require(t_sha(reconstructed)==t_sha(private),'exact parity-split private W')
    payload_full=full_vals.numel()*full_vals.element_size()+full_ids.numel()*full_ids.element_size()
    payload_even=even_vals.numel()*even_vals.element_size()+even_ids.numel()*even_ids.element_size()
    out=dict(A_train=at,full_private_columns=len(full_ids),full_private_bytes=payload_full,even_private_columns=len(even_ids),even_private_bytes=payload_even,private_split_exact=True,evaluations=[])
    for noise,h,ta,tb in test_sets:
        a=route(h,width,'invariant');b=route(h,width,'oriented')
        before=a@base;cases={}
        for name,oldW,newW,oldf,newf,old0,training,payload in (
          ('operation_MAP',mbase,mbase,h,h*mask,h@base0,mb,0),
          ('parity_route',odd,odd,a,b,before,bt,0),
          ('frozen_even_read',frozen,frozen,a,h,before,ft,0),
          ('private_full',base,full,a,h,before,pt,payload_full),
          ('private_even_split',split,reconstructed,a,h,before,pt,payload_even)):
            after=oldf@oldW;new=newf@newW;exact=t_sha(after)==t_sha(old0)
            if name!='operation_MAP':require(exact,'all fixed old held scores exactly protected')
            aa=accuracy(old0,ta);af=accuracy(after,ta);bc=accuracy(new,tb+N)
            good=lambda y,t:(y.argmax(dim=1)==t)&((y.topk(2).values[:,0]-y.topk(2).values[:,1])>1e-8)
            cases[name]=dict(A_before=aa,A_after=af,B=bc,A_retained=int((good(old0,ta)&good(after,ta)).sum()),A_exact=exact,B_scores_sha=t_sha(new),private_bytes=payload,B_training=training)
        require(cases['private_full']['B_scores_sha']==cases['private_even_split']['B_scores_sha'],'exact split paired full scores')
        out['evaluations'].append(dict(noise=noise,modes=cases))
    return dict(seed=seed,N=N,rho=rho,odd_width=width,detail=out)
def run(prior,assets,tmp):
    old=json.loads(prior.read_bytes());M=basis(22201,(4,256),assets,tmp)[:64].double();require(t_sha(M)==old['results']['native_22201']['basis_sha'],'actual initialized native source exact')
    matrices={'native_22201':M,'gaussian_22601':torch.randn(64,256,generator=torch.Generator().manual_seed(22601),dtype=torch.float64)}
    out={}
    for name,M in matrices.items():
        rows=[]
        for seed in (22611,22613):
            for N in (64,128):
                for rho in (.93,.98):
                    for w in (64,128):rows.append(case(M,N,rho,seed,w))
        out[name]=dict(basis_sha=t_sha(M),rows=rows)
    return dict(status='complete',result=out,no_native_return=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('prior',type=Path);p.add_argument('assets',type=Path);p.add_argument('tmp',type=Path);a=p.parse_args();torch.set_num_threads(1);a.out.write_text(json.dumps(run(a.prior,a.assets,a.tmp),indent=2)+'\n')
