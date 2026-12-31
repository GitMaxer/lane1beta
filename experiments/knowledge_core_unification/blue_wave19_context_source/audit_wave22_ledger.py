import argparse,json,time
from pathlib import Path
from dataclasses import replace
import numpy as np
from .fixture import design,source_fixture
from .wave22_ledger import compile_ledger,refit
from .wave22_fixed_theta import refit as uncached
from .wave21_revision import revise_context
from .context_reference_lease import ALL
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave18_context_charts.charts import infer
from ..blue_wave18_ca3_source_gate.gate import require

def audit(seed):
    _,old,_,_=design(seed);M0,C,U0,H=source_fixture(seed+17000);require(M0.digest()==old.owner.digest(),'canonical starting owner')
    t=time.perf_counter();L=compile_ledger(old,C);compile_time=time.perf_counter()-t;initial=old;first={k:old.posterior(k)for k in ALL}
    result=[]
    for step in range(3):
        N=ExperienceCore.restore(old.owner.snapshot());ctx=seed%3;n=revise_context(N,old.locations[ctx][1],old.axes[2])
        if step%2==0:
            plain,pr=uncached(old,N,C);new,next_ledger,cr=refit(old,N,C,L)
        else:
            new,next_ledger,cr=refit(old,N,C,L);plain,pr=uncached(old,N,C)
        exact=new.model.digest()==plain.model.digest();require(exact,'cached/uncached same full model')
        p={k:new.posterior(k)for k in ALL}
        result.append(dict(step=step,revisions=n,model_byte_equal=exact,protected_exact=sum(np.array_equal(p[k],old.posterior(k))for k in ALL if k[2]!=ctx),original_exact=sum(np.array_equal(p[k],first[k])for k in ALL),uncached_seconds=pr['seconds'],cached_seconds=cr['seconds'],changed_count_cells=cr['changed_count_cells']))
        for bad in (replace(L),next_ledger):
            try:refit(old,N,C,bad);raise AssertionError('bad ledger admitted')
            except ValueError:pass
        old,L=new,next_ledger
    require(result[-1]['original_exact']==27,'three actual revisions restore exact source probabilities')
    return dict(seed=seed,compile_seconds=compile_time,rows=result,stale_forged_refusals=6,native_ticks_added=0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (11443,11447,11453):
        try:r=audit(seed)
        except Exception as e:r=dict(seed=seed,error=type(e).__name__+': '+str(e))
        rows.append(r);a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,r.get('stale_forged_refusals',r.get('error')),flush=True)
