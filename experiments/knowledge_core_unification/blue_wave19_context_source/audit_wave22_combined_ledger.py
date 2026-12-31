import argparse,json,time
from pathlib import Path
import numpy as np
from .fixture import design,source_fixture
from .wave22_ledger import compile_ledger,refit
from .wave22_cached_read import read
from .wave21_revision import revise_context
from .context_reference_lease import ALL
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave18_context_charts.charts import fit
from ..blue_wave17_hypergraph.benchmark import FACETS
from ..blue_wave18_ca3_source_gate.gate import require
def audit(seed):
    _,old,_,_=design(seed);M,C,_,_=source_fixture(seed+17000);require(M.digest()==old.owner.digest(),'canonical M0 replica')
    L=compile_ledger(old,C,reader=read);initial={k:old.posterior(k)for k in ALL};rows=[]
    for step in range(3):
        N=ExperienceCore.restore(old.owner.snapshot());revise_context(N,old.locations[seed%3][1],old.axes[2])
        t=time.perf_counter();full,_=fit(N,C,FACETS);full_s=time.perf_counter()-t
        if step%2==0:
            plain,_,pr=refit(old,N,C,L);fast,NL,fr=refit(old,N,C,L,reader=read)
        else:
            fast,NL,fr=refit(old,N,C,L,reader=read);plain,_,pr=refit(old,N,C,L)
        require(fast.model.digest()==plain.model.digest(),'exact cached and plain ledger parity')
        fm=full['local_shared_theta'];p={k:fast.posterior(k)for k in ALL};n=sum(np.array_equal(p[k],old.posterior(k))for k in ALL if k[2]!=seed%3)
        rows.append(dict(step=step,full_model_parity=fm.topology==fast.model.topology and fm.charts==fast.model.charts and fm.source_pin==fast.model.source_pin,exact_ledger=True,protected_exact=n,original_exact=sum(np.array_equal(p[k],initial[k])for k in ALL),full_fit_seconds=full_s,plain_ledger_seconds=pr['seconds'],cached_ledger_seconds=fr['seconds']))
        old,L=fast,NL
    try:compile_ledger(old,C,reader=lambda *_:None);refused=False
    except ValueError:refused=True
    require(refused and rows[-1]['original_exact']==27,'external reader refusal and restoration')
    return dict(seed=seed,rows=rows,unverified_reader_refused=refused,native_ticks_added=0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (11483,11489,11491):
        try:r=audit(seed)
        except Exception as e:r=dict(seed=seed,error=type(e).__name__+': '+str(e))
        rows.append(r);a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,r.get('unverified_reader_refused',r.get('error')),flush=True)
