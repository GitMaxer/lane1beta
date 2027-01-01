"""A60 paired A58 seed/query panels: greedy vs no-starvation vs CAL
capacity allocation. Width 256/512D, all 50k BPE candidates, no runtime."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from .benchmark_matrix_geometry import Phase
from .adaptive_atlas_bands import MedianTree,LocalBands
from .capacity_band_allocator import floor_allocate,utility_allocate,monotonic_curve
from .benchmark_adaptive_atlas_bands import read
from .benchmark_blue_hmt_roles import ASSETS,UD,triples,verify,unit
from .benchmark_crossed_readers import TRAIN,DEV,top
from .benchmark_factored_binding import banks
from .benchmark_blocked_relation_atlas import pin
from .lazy_phase_source import CanonicalPhaseSource
from .role_binding import RoleBinding
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer,generation
from ziwago.core.sdr import CompositionalVSABPEEncoder
class Capacity(LocalBands):
    def __init__(self,phase,tree,policy,loads,curve):
        super().__init__(phase,tree,global_bands=0,adaptive=True);self.policy=policy;self.loads=loads;self.curve=curve
    def encode(self,bank):
        keys=self.keys(bank[:,:2]);v=self.phase.v[bank[:,2]];bound=keys*v
        route=self.route(bank[:,:2]);counts=np.bincount(route,minlength=self.tree.leaves)
        a=floor_allocate(counts,self.n)if self.policy=='floor'else utility_allocate(counts,self.n,self.loads,self.curve)
        C=np.concatenate([bound[route==j,:32*k].sum(0)for j,k in enumerate(a)]).astype(np.complex64)
        return C,a,counts
def calibrate(phase,cal,loads,rng,seed):
    curve=np.zeros((len(loads),phase.width//64+1))
    for i,n in enumerate(loads):
        b=np.asarray(banks(cal,[n],48,rng))
        C=phase.encode(b);y=b[:,0,2];key=phase.z[b[:,0,:2]]
        k=key[:,0,phase.perm[0]]*key[:,1,phase.perm[1]]
        for j in range(1,phase.width//64+1):
            c=C[:,:64*j].astype(np.float32);acc=0
            for noise in (0.,.3):
                q=c.copy()
                if noise:q=(q+noise*unit(np.random.default_rng(seed+n).normal(size=q.shape))*np.linalg.norm(q,axis=1,keepdims=True)).astype(np.float32)
                v=(q[:,::2]+1j*q[:,1::2])*np.conj(k[:,:32*j]);p=top(unit(RoleBinding.real(v)).astype(np.float32)@unit(phase.V[:,:64*j]).astype(np.float32).T)
                acc+=int((p==y).sum())
            curve[i,j]=acc/(2*len(b))
    return monotonic_curve(curve)
def run(seed,assets):
    rng=np.random.default_rng(seed);vp=assets/'data/gpt2/vocab.json';mp=assets/'data/gpt2/merges.txt';verify(vp,ASSETS['vocab.json']);verify(mp,ASSETS['merges.txt'])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);g0=generation(enc)
    f=set(triples(assets/'ud-ewt/en_ewt-ud-train.conllu',TRAIN,enc));cal=set(triples(assets/'ud-ewt/en_ewt-ud-dev.conllu',DEV,enc))-f
    held=set(triples(assets/'ud-gum/en_gum-ud-test.conllu',UD['gum'],enc)+triples(assets/'ud-pud/en_pud-ud-test.conllu',UD['pud'],enc))-f-cal
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));src=CanonicalPhaseSource(tab.bins,pin(g0),512)
    z=np.concatenate([src.rows(np.arange(i,min(i+512,src.vocab_size)))for i in range(0,src.vocab_size,512)])
    keys=np.asarray(sorted({x[:2]for x in f}),int)
    # Identical A58 random sequence for CAL/HELD bank selection.
    test=(4,8,16,32);_= {n:banks(np.array(sorted(cal),int),[n],48,rng)for n in test}
    T={n:np.asarray(banks(np.array(sorted(held),int),[n],96,rng))for n in test}
    loads=(1,2,4,8,16,32);out=[]
    for width in (256,512):
        phase=Phase(z,width,seed+23000);k=phase.z[keys];x=RoleBinding.real((k[:,0,phase.perm[0]]*k[:,1,phase.perm[1]])[:,:32]);tree=MedianTree.fit(x,4)
        curve=calibrate(phase,np.asarray(sorted(cal),int),loads,rng,seed)
        arms={'greedy':LocalBands(phase,tree,global_bands=0,adaptive=True),'floor':Capacity(phase,tree,'floor',loads,curve),'utility':Capacity(phase,tree,'utility',loads,curve)}
        rows=[]
        for n in test:
            for name,g in arms.items():
                stat={str(noise):read(g,T[n],0.,noise,seed+n)for noise in (0.,.3,.6)}
                unfunded=0
                for bank in T[n]:
                    _,a,c=g.encode(bank);unfunded+=int(a[int(g.route(bank[0,:2]))]==0)
                rows.append(dict(load=n,arm=name,held=stat,unfunded=unfunded))
                print(seed,width,n,name,stat['0.0']['correct'],unfunded,flush=True)
        out.append(dict(width=width,curve=curve.tolist(),loads=loads,rows=rows))
    assert generation(enc)==g0;return dict(seed=seed,results=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in (11701,11702,11703):
        r=run(seed,a.assets);out.append(r);Path(__file__).with_name('A60_RESULTS.json').write_text(json.dumps(dict(scope='paired A58 observed key banks, CAL capacity curve no starvation, no native',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
