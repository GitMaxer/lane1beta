"""M58 block-restricted null for cue-grounded physical child births.
Permuting effect observations only within a participant and parent
preserves participant-level nuisance. Max selection across K is compared.
This empirical null is not a universal confidence guarantee.
"""
import numpy as np
from .cue_grounded_refinement import refine
def qualify(x,y,q,z,groups,seed,*,draws=31):
    m,ch,opts=refine(x,y,q,z,seed)
    if ch is None:return m,None,opts,None,0
    rng=np.random.default_rng(seed+58000);groups=np.asarray(groups);ifinds=[np.flatnonzero(groups==g) for g in np.unique(groups)]
    if not any(len(ix)>1 for ix in ifinds):return m,None,opts,1.,0
    count=0;distinct=set()
    for _ in range(draws):
        perm=np.arange(len(y))
        for ix in ifinds:perm[ix]=rng.permutation(ix)
        distinct.add(tuple(perm))
        _,_,null=refine(x,y[perm],q,z,seed)
        best=min((v['ratio']+.015*v['k'] for v in null),default=float('inf'))
        count+=int(best<=ch['ratio']+.015*ch['k']+1e-12)
    p=(count+1)/(draws+1)
    return m,ch if p<=.05 and len(distinct)>=16 else None,opts,float(p),len(distinct)
