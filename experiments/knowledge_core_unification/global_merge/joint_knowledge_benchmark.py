"""Wave16 matched shared-owner joint path, independent pair oracle and cost."""
import argparse,json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np
from ..hkb.bound_world import PATHS,target
from ..hkb.contract import LABELS
from ..purple_vsa2_joint_trajectory_p101.test_joint_trajectory import alt,P,Q,AXES
from ..purple_vsa2_experience_joint_p106.test_experience_joint import setup,acquire

def timed(f):
    t=perf_counter_ns();x=f();return x,(perf_counter_ns()-t)/1e6

def run(seed,n,width):
    w,c,s,v,p,maps,cohort=setup(seed,n);acquire(c,s,cohort)
    q=w.queries["held-0"];before=c.digest();rows=[]
    for path in PATHS:
        packet=alt(q,[(P,P),(Q,Q)])
        dest=tuple(LABELS[i] for i in target(dict(zip(AXES,(P,P))),path,maps))
        # One shared owner/cache, no timing of independent copy or extra M.
        a=c.read_alternatives(packet,v,p,path,width=width,seed=seed,batched=True)
        b=c.read_alternatives(packet,v,p,path,width=width,seed=seed,batched=False)
        assert a.status==b.status=="inferred_alternatives"
        expected=np.zeros((3,3))
        for pair in ((P,P),(Q,Q)):
            t=target(dict(zip(AXES,pair)),path,maps)
            expected+=.5*np.outer(t[LABELS.index(dest[0])],t[LABELS.index(dest[1])])
        np.testing.assert_allclose(a.pair(*dest),expected,atol=1e-10,rtol=0.)
        np.testing.assert_allclose(b.pair(*dest),expected,atol=1e-10,rtol=0.)
        batch=[];ref=[];pair=[]
        for i in range(6):
            def call(is_batch):return c.read_alternatives(packet,v,p,path,width=width,seed=seed,batched=is_batch)
            if i%2:a,ta=timed(lambda:call(True));b,tb=timed(lambda:call(False))
            else:b,tb=timed(lambda:call(False));a,ta=timed(lambda:call(True))
            x,tc=timed(lambda:a.pair(*dest))
            np.testing.assert_allclose(x,b.pair(*dest),atol=1e-10,rtol=0.)
            batch.append(ta);ref.append(tb);pair.append(tc)
        rows.append(dict(path=path,batch_ms=median(batch),reference_ms=median(ref),pair_ms=median(pair),matches=6))
    assert c.digest()==before
    return dict(seed=seed,n=n,width=width,rows=rows,exact=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    rows=[]
    for n in (24,192):
        for width in (256,512):
            r=run(10501+n+width,n,width);rows.append(r);print(n,width,"PASS",flush=True)
    a.out.write_text(json.dumps(dict(scope="shared_owner_batched_conditional_pairs",rows=rows),indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
