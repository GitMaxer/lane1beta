import argparse,json
from pathlib import Path
import numpy as np
from .fixture import design,source_fixture
from .wave22_uncertainty import partial
from .wave22_fixed_theta import refit
from .wave22_probabilistic_lease import compile,query as old_query
from .wave22_probabilistic_locality import advance,query
from .context_reference_lease import compile as exact_compile,ALL
from ..global_merge.experience_core import ExperienceCore

def audit(seed,rate):
    _,old,_,_=design(seed);M,C,U,H=source_fixture(seed+17000);assert old.owner.digest()==M.digest()
    ctx=seed%3;new_owner=ExperienceCore.restore(M.snapshot());partial(new_owner,old.locations[ctx][1],old.axes[2],rate,seed+89);new,_=refit(old,new_owner,C)
    orig=exact_compile(old,tuple(c[2]for c in C),seed);base=compile(old,orig,C);fresh=compile(new,orig,C);local=advance(old,new,base,orig,C)
    rows=[]
    for k in ALL:
        a,ap,av=old_query(old,base,k);b,bp,bv=old_query(new,fresh,k);d,dp,dv=query(new,local,k)
        rows.append(dict(key=k,old_status=a,fresh_status=b,local_status=d,fresh_exact=bool(av is not None and bv is not None and ap==bp and np.array_equal(av,bv)),local_exact=bool(av is not None and dv is not None and ap==dp and np.array_equal(av,dv)),changed_guard_same=(b==d and bp==dp and (bv is None and dv is None or bv is not None and dv is not None and np.array_equal(bv,dv)))))
    protected=[r for r in rows if r['key'][2]!=ctx];changed=[r for r in rows if r['key'][2]==ctx]
    assert all(r['changed_guard_same']for r in changed)
    return dict(seed=seed,rate=rate,context=ctx,inherited=local.inherited,unchanged=local.unchanged,source_proofs=local.observed_proof,fresh_protected=sum(r['fresh_exact']for r in protected),local_protected=sum(r['local_exact']for r in protected),changed_guard_unchanged=sum(r['changed_guard_same']for r in changed),rows=rows,native_ticks_added=0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (11407,11417,11459,11473,11479):
        for rate in (.2,.45,.7):
            try:r=audit(seed,rate)
            except Exception as e:r=dict(seed=seed,rate=rate,error=type(e).__name__+': '+str(e))
            rows.append(r);a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,rate,r.get('fresh_protected',r.get('error')),r.get('local_protected'),flush=True)
