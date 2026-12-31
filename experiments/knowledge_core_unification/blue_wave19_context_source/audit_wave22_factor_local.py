import argparse,json
from pathlib import Path
import numpy as np
from .fixture import source_fixture
from .wave21_revision import revise_context
from .wave22_factor_local import posterior
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave18_context_charts.charts import fit,infer
from ..blue_wave17_hypergraph.benchmark import FACETS
from ..blue_wave18_ca3_source_gate.gate import require
def audit(seed):
    M,C,U,H=source_fixture(seed+17000);m=fit(M,C,FACETS)[0]['local_shared_theta'];axes=[tuple(FACETS[i]for i in a)for a,s in m.topology if len(a)==3];require(len(axes)==2 and not set(axes[0])&set(axes[1]),'two isolated learned factors')
    ctx=seed%3;N=ExperienceCore.restore(M.snapshot());revise_context(N,m.locations[ctx][1],axes[0][2]);n=fit(N,C,FACETS)[0]['local_shared_theta'];require(m.topology==n.topology,'fixed actual theta')
    rows=[]
    for j,f in enumerate(axes):
        for c in range(3):
            for x in range(3):
                for y in range(3):
                    a=posterior(M,m,f,(x,y),c);b=posterior(N,n,f,(x,y),c)
                    q={f[0]:x,f[1]:y};_,ag=infer(M,m,q,f[2],m.locations[c]);_,bg=infer(N,n,q,f[2],n.locations[c])
                    rows.append(dict(factor=j,key=(x,y,c),protected=bool(j==1 or c!=ctx),local_exact=bool(np.array_equal(a,b)),global_exact=bool(np.array_equal(ag,bg)),global_delta=float(np.max(abs(ag-bg))),local_global_error=max(float(np.max(abs(a-ag))),float(np.max(abs(b-bg))))))
    protected=[r for r in rows if r['protected']];require(all(r['local_exact']for r in protected),'isolated local preservation')
    return dict(seed=seed,axes=axes,context=ctx,protected=len(protected),local_exact=sum(r['local_exact']for r in protected),global_exact=sum(r['global_exact']for r in protected),max_global_protected_delta=max(r['global_delta']for r in protected),max_local_global_error=max(r['local_global_error']for r in rows),rows=rows,native_ticks_added=0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (11543,11549,11719,11723):
        try:r=audit(seed)
        except Exception as e:r=dict(seed=seed,error=type(e).__name__+': '+str(e))
        rows.append(r);a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,r.get('local_exact',r.get('error')),r.get('global_exact'),flush=True)
