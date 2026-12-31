import argparse,json,time
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.affine_capacity import AffineMemory
from experiments.knowledge_core_unification.hkb.bound_world import world
from experiments.knowledge_core_unification.hkb.erasure import restore
from experiments.knowledge_core_unification.hkb.superposition import values
from ..y241.packing import choose,materialize
from .interleave import Interleaver
SEEDS=(11351,11353,11369)


def physical_masks(width,n,rng,kind,trials=6):
    bits=(width-1).bit_length();rev=np.array([int(f'{i:0{bits}b}'[::-1],2) for i in range(width)])
    out=[]
    for _ in range(trials):
        start=int(rng.integers(width))
        if kind=='random':E=rng.choice(width,n,replace=False)
        elif kind=='burst':E=(start+np.arange(n))%width
        elif kind=='two_bursts':E=(np.r_[np.arange(n//2),width//2+np.arange(n-n//2)]+start)%width
        else:E=(rev[:n]+start)%width
        assert len(np.unique(E))==n;out.append(E)
    return out


def run():
    rows=[]
    for seed in SEEDS:
        w=world(seed,48)
        for width in (256,512):
            m=AffineMemory.acquire(w.body,('sense',),width=width,seed=seed,mode='dense');slots=tuple(s for b in m.blocks for s in b.slots);truth={s.key:m.recover(s.key)[1] for s in slots}
            for frac in (.25,.375,.5):
                plan=choose(slots,width,seed,frac,cal_seed=seed+4371);blocks=materialize(m,plan);perms=[Interleaver.compile(m.owner._owner.namespace,seed,b) for b in blocks]
                for j,kind in enumerate(('random','burst','two_bursts','periodic')):
                    rng=np.random.default_rng(seed+width+int(frac*1000)+j*8771+55513);masks=physical_masks(width,int(width*frac),rng,kind)
                    for mode in ('raw','interleaved'):
                        correct=bad=refused=0;err=0.;t=time.perf_counter_ns()
                        for E in masks:
                            for block,p in zip(blocks,perms,strict=True):
                                v=block.vector.copy() if mode=='raw' else p.encode(block.vector);v[E]=np.nan
                                out=restore(block.slots,seed,v if mode=='raw' else p.decode(v),simplex=True)
                                if out is None:refused+=len(block.slots);continue
                                for key,f in out.items():
                                    e=float(np.max(np.abs(values(f)-values(truth[key]))));err=max(err,e);correct+=e<1e-8;bad+=e>=1e-8
                            refused+=len(plan.unsupported)
                        ms=(time.perf_counter_ns()-t)/1e6;assert correct+bad+refused==len(slots)*len(masks)
                        rows.append(dict(seed=seed,width=width,fraction=frac,kind=kind,mode=mode,correct=int(correct),wrong=int(bad),refused=refused,max_error=err,blocks=len(blocks),payload=sum(len(b.payload) for b in blocks),ms=ms))
                print(seed,width,frac,flush=True)
    return dict(scope='explicit layout-only row permutation, same physical erasures, no native/factual claim; correlated slot outcomes',rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2,sort_keys=True,allow_nan=False)+'\n')
