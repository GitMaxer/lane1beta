"""M0→M1→M2 back to original facts, fixed source geometry calibration."""
import argparse,json,dataclasses
from pathlib import Path
import numpy as np
from .fixture import design,source_fixture,Source
from .wave21_revision import revise_context
from .context_reference_lease import compile,advance,encode,inverse,ALL
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave18_context_charts.charts import fit
from ..blue_wave17_hypergraph.benchmark import FACETS
from ..blue_wave18_ca3_source_gate.gate import require
from ..blue_wave17_hypergraph.hypergraph import observations

def audit(seed):
 _,source,_,_=design(seed);M0,C,U0,H=source_fixture(seed+17000);require(M0.digest()==source.owner.digest(),'canonical M0 replica')
 G=tuple(c[2]for c in C);lease0=compile(source,G,seed);ref={k:encode(source,lease0,k)[1]for k in ALL}
 M1=ExperienceCore.restore(M0.snapshot());U1=ExperienceCore.restore(U0.snapshot());context=source.locations[0][1];facet=source.axes[2]
 n=revise_context(M1,context,facet);m=revise_context(U1,context,facet);models,_=fit(M1,C,FACETS);s1=Source(M1,models['local_shared_theta'],source.axes,source.locations);lease1,a=advance(source,s1,lease0,G)
 stale=0
 for bads,badl in ((s1,lease0),(source,lease1),(s1,dataclasses.replace(lease1,parent='0'*64))):
  try:encode(bads,badl,ALL[0])
  except ValueError:stale+=1
 require(stale==3,'stale and forged lease refused')
 # Roll back facts via two further actual revisions, not by using M0 old pin.
 M2=ExperienceCore.restore(M1.snapshot());U2=ExperienceCore.restore(U1.snapshot());revised=0;held_revision=0
 for _ in range(2):revised+=revise_context(M2,context,facet);held_revision+=revise_context(U2,context,facet)
 models,_=fit(M2,C,FACETS);s2=Source(M2,models['local_shared_theta'],source.axes,source.locations);lease2,b=advance(s1,s2,lease1,G)
 require(len(a['protected'])==len(b['protected'])==18 and len(a['affected'])==len(b['affected'])==9,'revision locality')
 restored=sum(np.array_equal(ref[k],encode(s2,lease2,k)[1])for k in ALL);require(restored==27,'all carriers restore exactly at new authority generation')
 held_ok=[]
 for ss,U in ((s1,U1),(s2,U2)):
  hits=0;total=0
  for c,Q in enumerate(H):
   for r in observations(U,Q,FACETS,'validate'):
    x,y,z=(r.labels[FACETS.index(v)]for v in ss.axes);hits+=int(np.argmax(ss.posterior((x,y,c)))==z);total+=1
  require(hits==total,'independent held true factual revision');held_ok.append((hits,total))
 return dict(seed=seed,owners=[M0.digest(),M1.digest(),M2.digest()],leases=[lease0.digest(),lease1.digest(),lease2.digest()],reference_digest=lease0.calibration.digest(),protected_M1=len(a['protected']),affected_M1=len(a['affected']),protected_M2=len(b['protected']),affected_M2=len(b['affected']),restored_exact=restored,held=held_ok,stale_forged_refusals=stale,actual_source_revisions=[n,revised],independent_held_revisions=[m,held_revision],theta_fixed=a['theta_fixed']and b['theta_fixed'],native_ticks=0)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[11303,11311]);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
 for seed in a.seeds:
  try:rows.append(audit(seed))
  except Exception as e:rows.append(dict(seed=seed,error=type(e).__name__+': '+str(e),native_ticks=0))
  a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(rows[-1],flush=True)
