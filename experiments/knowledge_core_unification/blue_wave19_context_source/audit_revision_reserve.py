"""Actual HKB factual revision + independent rank acquisition + restoration."""
import argparse,json,dataclasses
from pathlib import Path
import numpy as np
from .fixture import design,source_fixture,Source
from .signed_reserve import FIT,HELD
from .wave21_revision import revise_context
from .revision_reserve import compile,transition,encode,inverse,ALL
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave18_context_charts.charts import fit
from ..blue_wave17_hypergraph.benchmark import FACETS
from ..blue_wave18_ca3_source_gate.gate import require
from ..blue_wave17_hypergraph.hypergraph import observations

def audit(seed):
 _,S0,_,_=design(seed);M0,C,U0,H=source_fixture(seed+17000);require(M0.digest()==S0.owner.digest(),'canonical snapshot');G=tuple(c[2]for c in C);Q=tuple(c[0]for c in C)
 L0=compile(S0,FIT,G,seed,bound=4.);old={k:encode(S0,L0,k)[1]for k in ALL};require(sum(z is not None for z in old.values())==15,'initial FIT carrier and held refusal');ctx=S0.locations[0][1];facet=S0.axes[2]
 M1=ExperienceCore.restore(M0.snapshot());U1=ExperienceCore.restore(U0.snapshot());n=revise_context(M1,ctx,facet);m=revise_context(U1,ctx,facet);models,_=fit(M1,C,FACETS);S1=Source(M1,models['local_shared_theta'],S0.axes,S0.locations);L1,a=transition(S0,S1,L0,G,Q,seed+1)
 require((a['protected'],a['affected'],a['new'],a['added_rank'])==(10,5,12,1),'factual update and actual orthogonal growth')
 M2=ExperienceCore.restore(M1.snapshot());U2=ExperienceCore.restore(U1.snapshot());n2=m2=0
 for _ in range(2):n2+=revise_context(M2,ctx,facet);m2+=revise_context(U2,ctx,facet)
 models,_=fit(M2,C,FACETS);S2=Source(M2,models['local_shared_theta'],S0.axes,S0.locations);L2,b=transition(S1,S2,L1,G,Q,seed+2)
 require((b['protected'],b['affected'],b['new'],b['added_rank'])==(18,9,0,0),'no refit when restoring facts')
 restored=sum(np.array_equal(encode(S2,L2,k)[1],old[k])for k in FIT);require(restored==15,'old FIT exact restored')
 stale=0
 for s,L in ((S1,L0),(S2,L1),(S2,dataclasses.replace(L2,bound=L2.bound*2))):
  try:encode(s,L,FIT[0])
  except ValueError:stale+=1
 require(stale==3,'stale and changed lease refusal');held=[]
 for ss,U in ((S1,U1),(S2,U2)):
  hits=0;total=0
  for c,Qh in enumerate(H):
   for r in observations(U,Qh,FACETS,'validate'):
    x,y,z=(r.labels[FACETS.index(v)]for v in ss.axes);hits+=int(np.argmax(ss.posterior((x,y,c)))==z);total+=1
  require(hits==total,'independent held truth');held.append((hits,total))
 return dict(seed=seed,owners=[M0.digest(),M1.digest(),M2.digest()],leases=[L0.digest(),L1.digest(),L2.digest()],source_revisions=[n,n2],held_revisions=[m,m2],first=a,restoration=b,old_FIT_restored=restored,held=held,authority_refusals=stale,native_ticks=0)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[11303,11311]);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
 for seed in a.seeds:
  try:rows.append(audit(seed))
  except Exception as e:rows.append(dict(seed=seed,error=type(e).__name__+': '+str(e),native_ticks=0))
  a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(rows[-1],flush=True)
