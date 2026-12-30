"""Third oriented source; exact A protection vs B collision and versioned COW."""
import argparse,json
from pathlib import Path
import torch
from native_flat_scope import require,t_sha
from audit_onset_transition_jacobian import basis
from benchmark_onset_factorial import examples,accuracy
from benchmark_onset_parity_capacity import clustered,features
from benchmark_parity_continual_readout import teach
from benchmark_parity_private_residual import route,col_archive
from parity_scope_cow import make,restore,receipt_pin
def fold(src,private,width):
    z=src.clone();z[:width]=private[:width];return z
def reconstruct(src,private,width):
    ids,vals=col_archive(src,private,width);z=src.clone();z[width:,ids]=vals;return z,ids,vals
def payload(ids,val):return ids.numel()*ids.element_size()+val.numel()*val.element_size()
def case(M,N,width,seed):
    g=torch.Generator().manual_seed(seed);p=clustered(N,.95,g,M.dtype);q=clustered(N,.95,g,M.dtype)
    t,aa,bb=examples(p,2,.15,g);u,_,cc=examples(q,2,.15,g);f=features(t@M,width);h=features(u@M,width);fa=route(f,width,'invariant')
    W=torch.zeros((256,5*N),dtype=M.dtype)
    order=lambda n:[torch.randperm(n,generator=g).tolist()for _ in range(4)]
    for o in order(len(t)):teach(W,fa,aa,o)
    wa=W.clone();wb=wa.clone()
    for o in order(len(t)):teach(wb,f,bb+N,o)
    sb=fold(wa,wb,width);b0,bids,bvals=reconstruct(sb,wb,width);require(t_sha(b0)==t_sha(wb),'B original exact scoped full score W')
    wc=sb.clone()
    for o in order(len(u)):teach(wc,h,cc+3*N,o)
    sc=fold(wa,wc,width);c0,cids,cvals=reconstruct(sc,wc,width);require(t_sha(c0)==t_sha(wc),'C exact scoped W')
    naive=sc.clone();naive[width:,bids]=bvals
    require(t_sha(naive[width:])==t_sha(wb[width:]),'B private even no leak C')
    overlay=make(naive,wb,width,'B','C-shared-odd')
    epin=receipt_pin(overlay);sc_pin=t_sha(sc);c_pin=t_sha(c0)
    rescued=restore(naive,overlay,'B','C-shared-odd',epin)
    require(t_sha(sc)==sc_pin and t_sha(c0)==c_pin,'B overlay read never mutates shared C scope')
    require(t_sha(rescued)==t_sha(wb),'B exact reconstructed')
    blocked=0
    for target,gen in [('A','C-shared-odd'),('C','C-shared-odd'),('B','B-shared-odd')]:
        try:restore(naive,overlay,target,gen,epin)
        except ValueError:blocked+=1
    require(blocked==3,'strict wrong scope generation refusal')
    rows=[]
    for noise in (.45,.75):
        v,a,b=examples(p,3,noise,g);z,_,c=examples(q,3,noise,g);ff=features(v@M,width);cf=features(z@M,width);af=route(ff,width,'invariant')
        sa=af@wa;sa1=af@sb;sa2=af@sc
        require(t_sha(sa)==t_sha(sa1)==t_sha(sa2) and t_sha(wa[width:])==t_sha(sb[width:])==t_sha(sc[width:]),'all A held full-vocab score bytes and protected even W exact')
        s0=ff@wb;s1=ff@naive;s2=ff@rescued;s3=cf@c0
        require(t_sha(s0)==t_sha(s2),'B rescued held scores byte exact')
        good=lambda y,t:(y.argmax(1)==t)&((y.topk(2).values[:,0]-y.topk(2).values[:,1])>1e-8)
        prev=good(s0,b+N);late=good(s1,b+N)
        transitions=dict(retained=int((prev&late).sum()),lost=int((prev&~late).sum()),gained=int((~prev&late).sum()))
        rows.append(dict(B_naive_transitions=transitions,noise=noise,A_before=accuracy(sa,a),A_after=accuracy(sa2,a),B_before=accuracy(s0,b+N),B_naive=accuracy(s1,b+N),B_cow=accuracy(s2,b+N),C=accuracy(s3,c+3*N),A_exact=True,B_cow_exact=True,B_naive_exact=t_sha(s0)==t_sha(s1),B_max_abs_drift=float((s0-s1).abs().max())))
    full_ids,full_vals=col_archive(wa,wb);return dict(seed=seed,N=N,width=width,rows=rows,B_private_even_bytes=payload(bids,bvals),C_private_even_bytes=payload(cids,cvals),B_odd_conflict_bytes=payload(overlay.ids,overlay.values),B_full_private_bytes=payload(full_ids,full_vals),conflicting_cols=len(overlay.ids),wrong_scope_refusals=blocked)
def run(prior,assets,tmp):
    old=json.loads(prior.read_bytes());M=basis(22201,(4,256),assets,tmp)[:64].double();require(t_sha(M)==old['results']['native_22201']['basis_sha'],'actual initialized source basis exact')
    ms={'native_22201':M,'gaussian_22901':torch.randn(64,256,generator=torch.Generator().manual_seed(22901),dtype=torch.float64)}
    return dict(status='complete',no_native_return=True,result={k:[case(v,N,w,s)for s in(22911,22913)for N in(64,128)for w in(64,128)]for k,v in ms.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for x in ('out','prior','assets','tmp'):p.add_argument(x,type=Path)
    a=p.parse_args();torch.set_num_threads(1);a.out.write_text(json.dumps(run(a.prior,a.assets,a.tmp),indent=2)+'\n')
