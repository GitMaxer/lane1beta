import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import PATHS,target
from experiments.knowledge_core_unification.hkb.contract import LABELS
from experiments.knowledge_core_unification.purple_vsa2_joint_trajectory_p101.test_joint_trajectory import alt,P,Q,MIX,AXES
from experiments.knowledge_core_unification.purple_vsa2_experience_joint_p106.test_experience_joint import setup,acquire
from ..y251.bounds import read_bounds,envelope
from ..y251.test_bounds import events
from .batch import batch_envelope,read_batch
def timed(f):
    t=perf_counter();x=f();return x,(perf_counter()-t)*1e3
def run():
    rows=[];components=[]
    for seed in (21271,21273,21277):
        rng=np.random.default_rng(seed);p=rng.dirichlet(np.ones(3));q=rng.dirichlet(np.ones(3))
        for n in (1,8,64,512):
            ev=np.array(events(rng.choice(512,n,replace=False))).reshape(-1,3,3);a=[];b=[];err=0.
            for j in range(7):
                if j%2:x,tx=timed(lambda:np.stack([envelope(p,q,m) for m in ev]));y,ty=timed(lambda:batch_envelope(p,q,ev))
                else:y,ty=timed(lambda:batch_envelope(p,q,ev));x,tx=timed(lambda:np.stack([envelope(p,q,m) for m in ev]))
                np.testing.assert_allclose(x,y,atol=2e-15,rtol=0.);err=max(err,float(np.max(abs(x-y))));a.append(tx);b.append(ty)
            components.append(dict(seed=seed,n=n,scalar_ms=median(a),batch_ms=median(b),max_abs_delta=err))
        for width in (256,512):
            w,c,s,v,p,maps,cohort=setup(seed);acquire(c,s,cohort);q=w.queries['held-0'];gen=c.digest()
            for path in PATHS:
                dest=tuple(LABELS[i] for i in target(dict(zip(AXES,(MIX,MIX))),path,maps))
                raw=alt(q,[(MIX,MIX),(P,Q)],masses=(.3,.7))
                for n in (1,8,64,512):
                    ev=events(rng.choice(512,n,replace=False));a=[];b=[];err=0.
                    for j in range(3):
                        if j%2:x,tx=timed(lambda:read_bounds(c,raw,v,p,path,*dest,ev,width=width,seed=seed));y,ty=timed(lambda:read_batch(c,raw,v,p,path,*dest,ev,width=width,seed=seed))
                        else:y,ty=timed(lambda:read_batch(c,raw,v,p,path,*dest,ev,width=width,seed=seed));x,tx=timed(lambda:read_bounds(c,raw,v,p,path,*dest,ev,width=width,seed=seed))
                        assert x.status==y.status=='bounded_inferred_candidate';np.testing.assert_allclose(x.bounds,y.bounds,atol=2e-15,rtol=0.)
                        err=max(err,float(np.max(abs(np.array(x.bounds)-y.bounds))));a.append(tx);b.append(ty)
                    rows.append(dict(seed=seed,width=width,path=path,n=n,scalar_ms=median(a),batch_ms=median(b),max_abs_delta=err))
            assert c.digest()==gen;print(seed,width,flush=True)
    return dict(scope='actual same-owner read, scalar Y251 vs vectorized; concurrent native job on CPU, paired timing not whole organism',components=components,rows=rows)
if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
