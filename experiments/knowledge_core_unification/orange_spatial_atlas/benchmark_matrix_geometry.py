"""A57 equal persistent real-coordinate budget: FHRR phase binding vs
complex/real outer product with a known-role key.

Inspired by Vishwakarma/Agostino PAM, not a reconstruction of their LM.
Conditional retrieval from actually observed SVO tuples and synthetic
banks; no answer mask, external truth, or native execution.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from .benchmark_blue_hmt_roles import ASSETS,UD,triples,verify,unit
from .benchmark_crossed_readers import TRAIN,DEV,top
from .benchmark_factored_binding import banks
from .benchmark_blocked_relation_atlas import pin
from .lazy_phase_source import CanonicalPhaseSource
from .nested_role_binding import NestedBinding
from .role_binding import RoleBinding
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer,generation
from ziwago.core.sdr import CompositionalVSABPEEncoder

def real(z):return RoleBinding.real(z)
def normalized(z):
    return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-12)

class Phase:
    def __init__(self,z,width,seed):
        self.z=z[:,:width//2];self.width=width;self.name='phase'
        b=NestedBinding.seeded(seed,width//64);self.perm=tuple(np.concatenate([np.asarray(x.permutations[k])+32*i for i,x in enumerate(b.bands)])for k in range(3))
        self.v=self.z[:,self.perm[2]];self.V=unit(real(self.v)).astype(np.float32)
    def encode(self,bank):
        z=self.z[bank];f=np.prod(np.stack([z[:,:,k,self.perm[k]]for k in range(3)],axis=0),axis=0)/np.sqrt(self.width//2)
        return real(f.sum(1))
    def query(self,C,key):
        q=self.z[key];v=C[:,::2]+1j*C[:,1::2]
        return real(v*np.conj(q[:,0,self.perm[0]]*q[:,1,self.perm[1]]))
    @property
    def chart_bytes(self):return sum(x.nbytes for x in self.perm)

class Matrix:
    def __init__(self,z,width,seed,key_complex,complex_):
        self.z=z[:,:width//2];self.width=width;self.complex=complex_;self.key_complex=key_complex
        self.name=('complex'if complex_ else'real')+'/'+str(key_complex)
        r=np.random.default_rng(seed);self.key_perm=tuple(r.permutation(width//2)[:key_complex]for _ in range(2))
        d=width//(2*key_complex)
        # Complex shape k*d complex storage (2*k*d real). Real shape
        # (2*k)*d real storage. v real dims d (complete phase pairs).
        self.value_perm=r.permutation(width//2)[:d if complex_ else d//2]
        vv=self.z[:,self.value_perm]
        self.v=normalized(vv if complex_ else real(vv))
        self.V=unit(real(self.v)if complex_ else self.v).astype(np.float32)
        assert self.key_count*self.value_count*(2 if complex_ else 1)==width
    @property
    def key_count(self):return self.key_complex*(1 if self.complex else 2)
    @property
    def value_count(self):return self.width//(2*self.key_complex)
    def key(self,key):
        z=self.z[key];v=z[...,0,self.key_perm[0]]*z[...,1,self.key_perm[1]]
        return normalized(v if self.complex else real(v))
    def encode(self,bank):
        k=self.key(bank[:,:,:2]);v=self.v[bank[:,:,2]]
        C=np.einsum('bni,bnj->bij',k,v)
        a=C.reshape(len(C),-1)
        return real(a)if self.complex else a
    def query(self,C,key):
        a=C[:,::2]+1j*C[:,1::2]if self.complex else C
        a=a.reshape(len(a),self.key_count,self.value_count);k=np.conj(self.key(key))
        v=np.einsum('bi,bij->bj',k,a)
        return real(v)if self.complex else v
    @property
    def chart_bytes(self):return sum(x.nbytes for x in self.key_perm)+self.value_perm.nbytes

def read(g,b,noise,seed):
    C=g.encode(b);assert C.shape==(len(b),g.width)
    if noise:
        rng=np.random.default_rng(seed);C+=noise*unit(rng.normal(size=C.shape))*np.linalg.norm(C,axis=1,keepdims=True)
    q=g.query(C,b[:,0,:2]);s=unit(q).astype(np.float32)@g.V.T
    p=top(s);y=b[:,0,2]
    true=s[np.arange(len(y)),y];s[np.arange(len(y)),y]=-np.inf
    return dict(correct=int((p==y).sum()),n=len(y),ties=int((p<0).sum()),mean_margin=float(np.mean(true-np.max(s,axis=1))))
def run(seed,assets):
    rng=np.random.default_rng(seed);vp=assets/'data/gpt2/vocab.json';mp=assets/'data/gpt2/merges.txt';verify(vp,ASSETS['vocab.json']);verify(mp,ASSETS['merges.txt'])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);g0=generation(enc)
    f=set(triples(assets/'ud-ewt/en_ewt-ud-train.conllu',TRAIN,enc))
    cal=set(triples(assets/'ud-ewt/en_ewt-ud-dev.conllu',DEV,enc))-f
    held=set(triples(assets/'ud-gum/en_gum-ud-test.conllu',UD['gum'],enc)+triples(assets/'ud-pud/en_pud-ud-test.conllu',UD['pud'],enc))-f-cal
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));src=CanonicalPhaseSource(tab.bins,pin(g0),512)
    z=np.concatenate([src.rows(np.arange(i,min(i+512,src.vocab_size)))for i in range(0,src.vocab_size,512)])
    loads=(1,2,4,8,16)
    C={n:np.asarray(banks(np.array(sorted(cal),int),[n],64,rng))for n in loads};T={n:np.asarray(banks(np.array(sorted(held),int),[n],96,rng))for n in loads}
    out=[]
    for width in (64,256,512):
        phase=Phase(z,width,seed+23000);arms=[phase]
        for complex_ in (True,False):
            for k in (2,4,8):
                arms.append(Matrix(z,width,seed+23000,k,complex_))
        rows=[]
        for n in loads:
            # CAL-select shape separately within real/complex family at
            # clean and .3 equally weighted; no HELD outcome used.
            calrows={}
            for g in arms:
                c0=read(g,C[n],0.,seed+n);c3=read(g,C[n],.3,seed+n)
                calrows[g.name]=dict(clean=c0,noise=c3,rank=c0['correct']+c3['correct'])
            chosen=[phase]+[max([a for a in arms if a.name.startswith(m)],key=lambda a:(calrows[a.name]['rank'],-a.key_complex))for m in ('complex','real')]
            for g in chosen:
                rows.append(dict(load=n,arm=g.name,cal=calrows,held={str(x):read(g,T[n],x,seed+n)for x in (0.,.3,.6)},
                    point_bytes=width*4,chart_bytes=g.chart_bytes,candidate_bytes=g.V.nbytes,output_real_dims=g.V.shape[1]))
                print(seed,width,n,g.name,rows[-1]['held']['0.0']['correct'],flush=True)
        out.append(dict(width=width,rows=rows))
    assert generation(enc)==g0;return dict(seed=seed,source_bytes=src.memory_bytes,vocab=len(z),fit=len(f),cal=len(cal),held=len(held),results=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);out=[]
    for seed in (11601,11602,11603):
        r=run(seed,a.assets);out.append(r);Path(__file__).with_name('A57_RESULTS.json').write_text(json.dumps(dict(scope='same FP32-equivalent point budget conditional phase or outer product geometry, CAL shape selection; no native ticks',reference='https://arxiv.org/abs/2604.05030v3',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
