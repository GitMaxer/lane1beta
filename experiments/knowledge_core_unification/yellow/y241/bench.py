import argparse,json,time
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.affine_capacity import AffineMemory
from experiments.knowledge_core_unification.hkb.bound_world import world
from experiments.knowledge_core_unification.hkb.erasure import restore
from experiments.knowledge_core_unification.hkb.superposition import values
from experiments.knowledge_core_unification.hkb.contract import encode
from .packing import choose,materialize
SEEDS=(11317,11321,11329)


def run():
    rows=[]
    for seed in SEEDS:
        w=world(seed,96)
        for width in (256,512):
            mem={mode:AffineMemory.acquire(w.body,('sense',),width=width,seed=seed,mode=mode) for mode in ('redundant','balanced','dense')}
            slots=tuple(s for b in mem['dense'].blocks for s in b.slots);truth={s.key:mem['dense'].recover(s.key)[1] for s in slots}
            for frac in (.25,.375,.5):
                rng=np.random.default_rng(seed+width+int(frac*1000)+55513);masks=[rng.choice(width,int(width*frac),replace=False) for _ in range(12)]
                for mode in ('redundant','balanced','dense','cap_only','geometry'):
                    checks=0;unsupported=();plan_ms=0.
                    if mode in mem:blocks=mem[mode].blocks
                    else:
                        t=time.perf_counter_ns();p=choose(slots,width,seed,frac,cal_seed=seed+4371,calibrate=mode=='geometry');blocks=materialize(mem['dense'],p);plan_ms=(time.perf_counter_ns()-t)/1e6;checks=p.checked;unsupported=p.unsupported
                    correct=refused=bad=0;err=0.;t=time.perf_counter_ns()
                    for E in masks:
                        for b in blocks:
                            v=b.vector.copy();v[E]=np.nan;res=restore(b.slots,seed,v,simplex=True)
                            if res is None:refused+=len(b.slots);continue
                            for k,f in res.items():
                                d=float(np.max(np.abs(values(f)-values(truth[k]))));err=max(err,d);correct+=d<1e-8;bad+=d>=1e-8
                        refused+=len(unsupported)
                    read_ms=(time.perf_counter_ns()-t)/1e6;assert correct+refused+bad==len(slots)*len(masks)
                    payload=sum(len(b.payload) for b in blocks);directory=len(encode([[(s.key,hex(s.mask),s.proof) for s in b.slots] for b in blocks]))
                    rows.append(dict(seed=seed,width=width,fraction=frac,mode=mode,blocks=len(blocks),slots=len(slots),payload=payload,directory=directory,correct=int(correct),refused=refused,bad=int(bad),max_error=err,checks=checks,plan_ms=plan_ms,read_ms=read_ms,unsupported=len(unsupported)))
                print(seed,width,frac,flush=True)
    return dict(scope='fresh common held-coordinate masks; layout planning only; slot outcomes correlated within pages; no native/factual claim',rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2,sort_keys=True,allow_nan=False)+'\n')
