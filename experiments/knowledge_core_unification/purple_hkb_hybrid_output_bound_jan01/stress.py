"""Preregistered metadata-only search for a finite rowspace witness where
L1 dual outperforms L2 pseudo-inverse bound under the same tolerance. No
actual target labels, cal/guard labels or held outcomes consumed. Adversarial
stress, not prevalence estimate."""
from time import perf_counter
import numpy as np
from ..purple_hkb_boolean_route_jan01.lookup import design
from ..purple_hkb_triple_route_jan01.routes import all_cells
from ..purple_hkb_scope_identifiability_jan01.scope import structural_upper,certify_rows
from .proof import dual_bound

# This controlled metadata selection uses *zero* pilot coefficient (just
# nominal measurement envelope), not hypothetical source outcomes. Actual
# source values are authored independently after selecting the whole pool.
def find(lib,fam,axis,pool,eps,seed,n=8,max_trials=750):
    t=perf_counter();Dcells=all_cells(0);D=design(lib,fam,Dcells);pool=np.asarray(pool);A=design(lib,fam,pool);rng=np.random.default_rng(seed);picked=[];witness=None;trials=0
    for k in range(4):
        ix=np.flatnonzero(pool[:,axis]==k);di=Dcells[:,axis]==k;d=D[di];upper=structural_upper(lib,fam,Dcells[di])
        if upper!=4:return None,dict(reason="metadata structural upper unsupported",category=k,upper=upper)
        if len(ix)<n:return None,dict(reason='metadata capacity insufficient',category=k,pool=len(ix))
        best=None;challenger=None
        # First category searches an explicit D-opt vs L1 challenge; other
        # categories pick strongest standard full design independently.
        for _ in range(max_trials):
            v=ix[rng.choice(len(ix),n,False)];a=A[v];s=np.linalg.svd(a,compute_uv=False)
            if s[-1]/s[0]<1e-4:continue
            p=np.max(np.sum(abs(d@np.linalg.pinv(a,rcond=1e-12)),axis=1));trials+=1
            if best is None or p<best[0]:best=(p,v)
            if k!=0 or not 1.05e-6<eps*p<2e-6:continue
            q,m=dual_bound(a,np.zeros(n),np.zeros(4),d,upper,eps,True)
            if q is not None and m['pinv_max']>1.05e-6 and m['dual_max']<9e-7:
                challenger=(v,m);break
        if k==0:
            if challenger is None:return None,dict(reason='no metadata-only L1 challenge within bounded search',trials=trials,wall_ms=(perf_counter()-t)*1000)
            v,m=challenger;witness=m
        elif best is not None:v=best[1]
        else:return None,dict(reason='no robust metadata category',category=k)
        picked.extend(tuple(map(int,pool[j]))for j in v)
    return picked,dict(reason=None,method='metadata stress with zero nominal pilot',trials=trials,witness=witness,counts=[n]*4,wall_ms=(perf_counter()-t)*1000)
