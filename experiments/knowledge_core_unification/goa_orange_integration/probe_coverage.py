"""G37 explicit candidate geometry for bounded additional probe ordering.

Uses only supplied candidate coordinates, model correction magnitudes and
eligibility; never observations/held answers. Coverage ordering is advisory,
not HKB acceptance or scientific truth. Four distinct questions.
"""
from dataclasses import dataclass,field
import numpy as np

@dataclass(frozen=True)
class ProbeOrder:
    indices:tuple[int,...]
    eligible:int
    pool:int
    pair_distances:int
    numeric_bytes:int
    execution_permitted:bool=field(default=False,init=False)

def coverage_order(menu,eligible,correction,*,tolerance,policy='facility',budget=4):
    x=np.asarray(menu,dtype=float);v=np.asarray(correction,dtype=float);ix=np.asarray(eligible)
    if x.ndim!=2 or len(x)>4096 or v.shape!=(len(x),)or not np.isfinite(x).all()or not np.isfinite(v).all() or ix.ndim!=1 or ix.dtype.kind not in 'iu' or len(ix)<budget or len(set(ix.tolist()))!=len(ix)or min(ix)<0 or max(ix)>=len(x)or budget!=4 or policy not in ('facility','stratified')or not np.isfinite(tolerance)or tolerance<0:
        raise ValueError('finite bounded distinct explicit probe pool')
    pool=np.sort(ix)
    if policy=='stratified':
        likely=pool[np.abs(v[pool])>tolerance]
        if len(likely)>=budget:pool=likely
    y=x[pool];mean=y.mean(0);scale=np.maximum(y.std(0),1e-12);z=(y-mean)/scale
    norm=np.sum(z*z,axis=1);dist=np.maximum(norm[:,None]+norm[None,:]-2*z@z.T,0.)
    # Incrementally minimize total nearest representative squared distance.
    # This is fixed geometric coverage, not an estimated distribution of
    # future errors or an adaptive query using returned answers.
    nearest=np.full(len(pool),np.inf);chosen=[]
    if policy=='stratified':
        order=np.argsort(np.abs(v[pool]),kind='stable')
        strata=np.array_split(order,budget)
    else:strata=tuple(np.arange(len(pool))for _ in range(budget))
    for options in strata:
        remain=np.array([i for i in options if i not in chosen],dtype=int)
        candidate=np.minimum(nearest[:,None],dist[:,remain]).sum(0)
        # Exact deterministic source index tie rule via lexsort.
        j=int(remain[np.lexsort((pool[remain],candidate))[0]])
        chosen.append(j);nearest=np.minimum(nearest,dist[:,j])
    return ProbeOrder(tuple(int(pool[j])for j in chosen),len(ix),len(pool),len(pool)**2,dist.nbytes+z.nbytes+norm.nbytes+nearest.nbytes)
