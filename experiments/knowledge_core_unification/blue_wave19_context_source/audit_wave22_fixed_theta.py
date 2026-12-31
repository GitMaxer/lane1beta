import argparse,json,time
from pathlib import Path
import numpy as np
from .fixture import design,source_fixture,Source
from .wave22_fixed_theta import refit
from .wave21_revision import revise_context
from .wave22_uncertainty import partial
from .context_reference_lease import ALL
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave18_context_charts.charts import fit,infer
from ..blue_wave17_hypergraph.benchmark import FACETS
from ..blue_wave18_ca3_source_gate.gate import require

def audit(seed,kind):
    _,old,_,_=design(seed);M0,C,U0,H=source_fixture(seed+17000);require(M0.digest()==old.owner.digest(),'exact old owner')
    M1=ExperienceCore.restore(M0.snapshot());ctx=seed%3
    if kind=='full':n=revise_context(M1,old.locations[ctx][1],old.axes[2])
    else:n=partial(M1,old.locations[ctx][1],old.axes[2],.45,seed+89)
    t=time.perf_counter();m,_=fit(M1,C,FACETS);full_time=time.perf_counter()-t
    candidate,receipt=refit(old,M1,C);full=Source(M1,m['local_shared_theta'],old.axes,old.locations);same=full.model.topology==candidate.model.topology
    rows=[]
    for k in ALL:
        x,y,c=k;cue={old.axes[0]:x,old.axes[1]:y}
        _,p=infer(M1,candidate.model,cue,old.axes[2],old.locations[c],diagnostic=True)
        _,q=infer(M1,full.model,cue,old.axes[2],old.locations[c],diagnostic=True)
        rows.append(dict(key=k,protected=bool(np.array_equal(p,old.posterior(k))),posterior_exact=bool(np.array_equal(p,q)),l1=float(np.abs(p-q).sum())))
    return dict(seed=seed,kind=kind,revised_packets=n,source_pin_equal=full.model.source_pin==candidate.model.source_pin,full_theta_equals_frozen=same,exact_chart_counts=full.model.charts==candidate.model.charts if same else False,posterior_exact=sum(r['posterior_exact']for r in rows),protected_exact=sum(r['protected']for r in rows if r['key'][2]!=ctx),full_fit_seconds=full_time,receipt=receipt,rows=rows,native_ticks=0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (11423,11427,11431,11437):
        for kind in ('full','partial'):
            try:r=audit(seed,kind)
            except Exception as e:r=dict(seed=seed,kind=kind,error=type(e).__name__+': '+str(e))
            rows.append(r);a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,kind,r.get('posterior_exact',r.get('error')),flush=True)
