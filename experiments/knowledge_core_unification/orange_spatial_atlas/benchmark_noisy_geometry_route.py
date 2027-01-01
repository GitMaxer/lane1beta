"""A62 noisy known-pair key routing independent of exact identity.
Actual source bank, synthetic bounded key perturbation per harmonic band,
full vocabulary candidate scores. No source authorization from geometry.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from .benchmark_matrix_geometry import Phase
from .adaptive_atlas_bands import MedianTree
from .capacity_band_allocator import floor_allocate
from .geometric_route_certificate import possible_leaves
from .benchmark_blue_hmt_roles import ASSETS,UD,triples,verify,unit
from .benchmark_crossed_readers import TRAIN,DEV,top
from .benchmark_factored_binding import banks
from .benchmark_blocked_relation_atlas import pin
from .lazy_phase_source import CanonicalPhaseSource
from .role_binding import RoleBinding
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer,generation
from ziwago.core.sdr import CompositionalVSABPEEncoder

def read_batch(phase,tree,bank,noise,seed):
    rng=np.random.default_rng(seed);L=len(bank);W=phase.width//2
    z=phase.z[bank[:,:,:2]];key=z[:,:,0,phase.perm[0]]*z[:,:,1,phase.perm[1]]
    value=phase.v[bank[:,:,2]];bound=key*value
    routes=tree.route(RoleBinding.real(key[...,:32]))
    # Clean source-key assignments; no missing-object input to router.
    clean=key[:,0,:];delta=rng.normal(size=(L,W//32,64));delta=unit(delta)*noise*np.sqrt(32);delta=delta[...,::2]+1j*delta[...,1::2]
    noisy=clean+delta.reshape(L,W);raw=RoleBinding.real(noisy[:,:32]);eps=noise*np.sqrt(32)
    hard=tree.route(raw);possible=[possible_leaves(tree,r,float(eps))for r in raw]
    assert all(int(r[0])in p for r,p in zip(routes,possible)) # mathematical guard test, no target
    cells=defaultdict(list);pred=np.full((L,4),-1,int);best=np.full((L,4),-np.inf);margin=best.copy()
    # Read each plausible cell only, and the hard leaf, with same noisy key.
    # Shape determined from source counts, not query identity or target.
    for i,b in enumerate(bound):
        a=floor_allocate(np.bincount(routes[i],minlength=4),phase.width//64)
        for j in sorted(set(possible[i])|{int(hard[i])}):
            k=a[j];d=32*k
            if not d or not (routes[i]==j).any():continue
            C=b[routes[i]==j,:d].sum(0).astype(np.complex64)
            q=RoleBinding.real(C*np.conj(noisy[i,:d]));cells[d].append((i,j,q))
    for d,rows in cells.items():
        I,J=zip(*[(i,j)for i,j,q in rows]);Q=unit(np.stack([q for i,j,q in rows])).astype(np.float32)
        s=Q@unit(phase.V[:,:2*d]).astype(np.float32).T
        p=top(s);a=s.argmax(1);m=s[np.arange(len(s)),a];s[np.arange(len(s)),a]=-np.inf
        pred[I,J]=p;best[I,J]=m;margin[I,J]=m-s.max(1)
    y=bank[:,0,2];hp=pred[np.arange(L),hard];cert=np.array([hp[i]if len(p)==1 else -1 for i,p in enumerate(possible)])
    def merge(s,limit):
        out=np.full(L,-1,int)
        for i,p in enumerate(possible):
            if len(p)>limit:continue
            j=max(p,key=lambda j:s[i,j])
            if np.isfinite(s[i,j]):out[i]=pred[i,j]
        return out
    # Global phase reference with same FP32 persistent budget and noisy key.
    C=bound.sum(1).astype(np.complex64);q=RoleBinding.real(C*np.conj(noisy));p=top(unit(q).astype(np.float32)@phase.V.T)
    def stat(v):
        return dict(correct=int((v==y).sum()),wrong=int(((v>=0)&(v!=y)).sum()),refused=int((v<0).sum()))
    return dict(n=L,route_correct=int((hard==routes[:,0]).sum()),unique_certified=sum(len(p)==1 for p in possible),true_leaf_contained=L,mean_plausible=float(np.mean([len(p)for p in possible])),
        global_phase=stat(p),hard=stat(hp),certified_only=stat(cert),union_score=stat(merge(best,4)),union_margin=stat(merge(margin,4)),union2_margin=stat(merge(margin,2)))

def run(seed,assets):
    rng=np.random.default_rng(seed);vp=assets/'data/gpt2/vocab.json';mp=assets/'data/gpt2/merges.txt';verify(vp,ASSETS['vocab.json']);verify(mp,ASSETS['merges.txt'])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);g0=generation(enc)
    f=set(triples(assets/'ud-ewt/en_ewt-ud-train.conllu',TRAIN,enc));cal=set(triples(assets/'ud-ewt/en_ewt-ud-dev.conllu',DEV,enc))-f
    held=set(triples(assets/'ud-gum/en_gum-ud-test.conllu',UD['gum'],enc)+triples(assets/'ud-pud/en_pud-ud-test.conllu',UD['pud'],enc))-f-cal
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));src=CanonicalPhaseSource(tab.bins,pin(g0),512)
    z=np.concatenate([src.rows(np.arange(i,min(i+512,src.vocab_size)))for i in range(0,src.vocab_size,512)])
    keys=np.asarray(sorted({x[:2]for x in f}),int);out=[]
    for width in (256,512):
        phase=Phase(z,width,seed+23000);k=phase.z[keys];x=RoleBinding.real((k[:,0,phase.perm[0]]*k[:,1,phase.perm[1]])[:,:32]);tree=MedianTree.fit(x,4)
        for n in (8,16,32):
            T=np.asarray(banks(np.array(sorted(held),int),[n],96,rng))
            for noise in (0.,.1,.3,.6):
                d=read_batch(phase,tree,T,noise,seed+n);out.append(dict(width=width,load=n,noise=noise,**d))
                print(seed,width,n,noise,d['route_correct'],d['unique_certified'],d['global_phase'],d['hard'],d['union_margin'],flush=True)
    assert generation(enc)==g0;return dict(seed=seed,rows=out,vocab=len(z))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in (12001,12002,12003):
        r=run(seed,a.assets);out.append(r);Path(__file__).with_name('A62_RESULTS.json').write_text(json.dumps(dict(scope='noisy observed pair geometry, conservative route uncertainty set, full-vocab numerical read, not identity/source authority',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
