"""Detached simultaneous two-role family certificate on measured source spheres.

No candidate installation, native state, target-dependent inference, or proof
from a failed nonconvex search. A positive numerical support witness bounds
all radius-limited corrections satisfying the declared source-specific norm
corridors and protected-coordinate drift on frozen observed training rows.
"""
from __future__ import annotations

import hashlib
import math
import numpy as np

from tools.probes.sll_minimal_intervention import _dual


def _real(value, name):
    v=np.asarray(value)
    if v.dtype.kind not in 'iuf' or v.size>262144:
        raise ValueError(f'Invalid bounded real {name}')
    v=v.astype(np.float64,copy=False)
    if not np.isfinite(v).all() or (v.size and np.max(np.abs(v))>1e8):
        raise ValueError(f'Out-of-domain {name}')
    return v


def _budget(value,name,maximum,positive=False):
    if (type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=maximum
            or (positive and value==0)):
        raise ValueError(f'Invalid {name}')
    return float(value)


def _project(x,q):
    return x-(x@q)@q.T if q.shape[1] else x


def protected_basis(rows,d):
    x=_real(rows,'old train protection rows')
    if x.size==0:return np.empty((d,0),dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=d or len(x)>64:
        raise ValueError('Bounded old train rows required')
    _,s,vt=np.linalg.svd(x,full_matrices=False)
    rank=int(np.count_nonzero(s>max(x.shape)*np.finfo(float).eps*s[0])) if len(s) else 0
    return vt[:rank].T.copy()


def _witness(signed,deficit,W,Q,norm_tol,radius,drift,lam):
    """Any nonnegative simplex coefficient vector yields a valid support bound.

    The free-radius term permits *rounded* norm and protected-coordinate drift:
    each column's protected length may shrink by at most drift, and the sum of
    protected contributions is bounded by the global drift times ||GQ||_F.
    """
    if (lam.shape!=(len(signed),) or not np.isfinite(lam).all()
        or np.any(lam<0) or not math.isclose(float(lam.sum()),1.,abs_tol=1e-12)):
        raise ValueError('Invalid explicit simplex witness')
    d=lam@signed;p=_project(d,Q);qv=d-p
    pd=float(np.linalg.norm(p));qd=float(np.linalg.norm(qv))
    full=float(np.linalg.norm(d))
    source_norm=np.linalg.norm(W,axis=1)
    wfree=_project(W,Q);wfixed=W-wfree
    min_fixed=np.maximum(0.,np.linalg.norm(wfixed,axis=1)-drift)
    free_cap=np.sqrt(np.maximum(0.,(source_norm+norm_tol)**2-min_fixed**2))
    protect_support=drift*math.sqrt(2.)*qd
    # G=(d,-d); constrain both measured source spheres separately, not to
    # a shared unit radius. Preserve the actual source translation term.
    sphere=float(free_cap.sum()*pd-p@(wfree[0]-wfree[1])+protect_support)
    supports={'frobenius_ball':radius*math.sqrt(2.)*full,
              'protected_ball':radius*math.sqrt(2.)*pd+protect_support,
              'source_sphere_protected':sphere}
    key=min(supports,key=supports.get);bound=supports[key]
    weighted=float(lam@deficit);raw=weighted-bound
    guard=1e-8*max(1.,abs(weighted),abs(bound),float(np.abs(deficit).max()),
                     radius*math.sqrt(2.)*full,source_norm.sum()*full)
    if not all(math.isfinite(v) for v in (*supports.values(),weighted,raw,guard)):
        raise ValueError('Nonfinite numerical support witness')
    return dict(lambda_values=lam.tolist(),weighted_deficit=weighted,
                support_bounds=supports,selected_support=key,raw_gap=raw,
                numerical_guard=guard,lower_shortfall=max(0.,raw-guard),
                radius_infeasible_witness=raw>guard,
                source_free_norm_caps=free_cap.tolist())


def _simplex(v):
    u=np.sort(v)[::-1];c=np.cumsum(u)-1
    i=np.arange(1,len(v)+1)
    valid=np.flatnonzero(u-c/i>0)
    if not len(valid):return np.full(len(v),1/len(v))
    out=np.maximum(v-c[valid[-1]]/(valid[-1]+1),0.)
    return out/out.sum()


def _search_witness(signed,deficit,W,Q,norm_tol,radius,drift,dual):
    n=len(signed);best=None;count=0
    def try_lam(lam):
        nonlocal best,count
        result=_witness(signed,deficit,W,Q,norm_tol,radius,drift,lam)
        count+=1
        if best is None or result['raw_gap']-result['numerical_guard']>best['raw_gap']-best['numerical_guard']:best=result
    try_lam(np.full(n,1/n))
    for i in range(n):
        lam=np.zeros(n);lam[i]=1;try_lam(lam)
        for j in range(i):
            lam=np.zeros(n);lam[i]=lam[j]=.5;try_lam(lam)
    if dual.sum()>0:try_lam(dual/dual.sum())
    # Bounded deterministic projected subgradient ascent on each separately
    # concave support-gap objective. The maximum over their witnesses remains
    # valid independently of convergence or of the selected search path.
    xp=_project(signed,Q);xq=signed-xp
    wfree=_project(W,Q);wfixed=W-wfree;norms=np.linalg.norm(W,axis=1)
    cap=float(np.sqrt(np.maximum(0.,(norms+norm_tol)**2
                      -np.maximum(0.,np.linalg.norm(wfixed,axis=1)-drift)**2)).sum())
    L=max(1.,float(np.linalg.norm(deficit)),float(np.linalg.norm(signed))*
          (radius*math.sqrt(2.)+cap+float(np.linalg.norm(wfree[0]-wfree[1]))+drift*math.sqrt(2.)))
    def unit(v):
        a=float(np.linalg.norm(v))
        return v/a if a>1e-20 else np.zeros_like(v)
    for variant in ('ball','protected','sphere'):
        lam=np.asarray(best['lambda_values']).copy()
        for k in range(48):
            d=lam@signed;p=lam@xp;q=lam@xq
            if variant=='ball':grad=deficit-radius*math.sqrt(2.)*(signed@unit(d))
            elif variant=='protected':grad=deficit-radius*math.sqrt(2.)*(xp@unit(p))-drift*math.sqrt(2.)*(xq@unit(q))
            else:grad=deficit-cap*(xp@unit(p))+xp@(wfree[0]-wfree[1])-drift*math.sqrt(2.)*(xq@unit(q))
            lam=_simplex(lam+grad/(L*math.sqrt(k+1)))
            try_lam(lam)
    best['evaluated_simplex_witnesses']=count
    best['optimum_claimed']=False
    return best


def score_roles(features,labels,projector,columns,margin):
    x=_real(features,'observed role features');w=np.asarray(projector)
    y=np.asarray(labels)
    if (x.ndim!=2 or not len(x) or len(x)>64 or w.ndim!=2 or x.shape[1]!=w.shape[0]
            or y.shape!=(len(x),) or y.dtype.kind not in 'iu' or not set(y.tolist())<={-1,1}
            or type(columns) is not tuple or len(columns)!=2 or columns[0]==columns[1]
            or any(type(c) is not int or not 0<=c<w.shape[1] for c in columns)
            or w.dtype not in (np.dtype('float32'),np.dtype('float64'))):
        raise ValueError('Invalid role observation geometry')
    w=_real(w,'projector')
    margin=_budget(margin,'margin',2.,True)
    scores=x@w
    t=np.where(y==1,columns[0],columns[1]);r=np.where(y==1,columns[1],columns[0])
    rows=np.arange(len(x));pair=scores[rows,t]-scores[rows,r]
    target=scores[rows,t].copy();scores[rows,t]=-np.inf
    strongest=scores.max(axis=1);full=target-strongest
    guard=1e-7*np.maximum(1.,np.abs(target)+np.abs(strongest))
    return dict(rows=len(x),signed_pair_margins=pair.tolist(),full_registered_margins=full.tolist(),
                paired_margin_pass=int(np.count_nonzero(pair>=margin)),
                full_registered_margin_pass=int(np.count_nonzero(full>=margin+guard)),
                min_pair_margin=float(pair.min()),min_full_margin=float(full.min()),
                arithmetic='FP64 on source-dtype rounded observations/projector')


def fit_source_spheres(features,labels,projector,columns,protected,*,margin=.05,radius=2.,drift=1e-5,
                       sweeps=64,outer_steps=8):
    """Train-only simultaneous pairwise role fit; detached candidate and witness.

    Exactly two declared nonzero source columns may change. The sphere
    retraction targets their actual measured free norms; every accepted
    candidate is independently source-dtype rounded and audited. No full
    vocabulary supervision beyond independent train/heldout scans. A feasible
    pairwise candidate need not have an actual winning full-vocabulary margin.
    """
    w=np.asarray(projector)
    x=_real(features,'train role observations');y=np.asarray(labels)
    if (w.ndim!=2 or w.shape[1]<2 or w.shape[0]<1 or w.size>262144
         or w.dtype not in (np.dtype('float32'),np.dtype('float64')) or
         x.ndim!=2 or not 2<=len(x)<=64 or x.shape[1]!=w.shape[0] or
         y.shape!=(len(x),) or y.dtype.kind not in 'iu' or set(y.tolist())!={-1,1}
         or type(columns) is not tuple or len(columns)!=2 or columns[0]==columns[1]
         or any(type(c) is not int or not 0<=c<w.shape[1] for c in columns)
         or type(sweeps) is not int or not 1<=sweeps<=128 or
         type(outer_steps) is not int or not 0<=outer_steps<=16):
        raise ValueError('Invalid bounded train-only role fit')
    _real(w,'projector')
    margin=_budget(margin,'margin',2.,True);radius=_budget(radius,'radius',16.);drift=_budget(drift,'drift',.001)
    Q=protected_basis(protected,w.shape[0])
    original=w[:,columns].T.copy();W=original.astype(np.float64)
    norms=np.linalg.norm(W,axis=1)
    # A rounded candidate may differ only at FP32/64 arithmetic scale. This
    # allowance also enters the support proof; zero sources remain frozen.
    nt=2e-6*np.maximum(1.,norms)
    if np.any(norms<=1e-12):
        return dict(status='ABSTAIN_ZERO_SOURCE_COLUMN',release_permitted=False),None
    pf=_project(W,Q);fixed=W-pf;free_norm=np.linalg.norm(pf,axis=1)
    signed=x*y[:,None];A=_project(signed,Q)
    base=signed@(W[0]-W[1]);deficit=margin-base
    K=2.*(A@A.T);dual=_dual(K,deficit,sweeps)
    witness=_search_witness(signed,deficit,W,Q,nt,radius,drift,dual)
    def verify(values):
        v=np.asarray(values)
        c=v.astype(np.float64);delta=c-W
        if v.dtype!=original.dtype or v.shape!=original.shape or not np.isfinite(c).all():
            raise ValueError('Invalid rounded source sphere proposal')
        norms_err=np.abs(np.linalg.norm(c,axis=1)-norms)
        r=float(np.linalg.norm(delta));d=float(np.linalg.norm(delta@Q))
        mm=signed@(c[0]-c[1])
        safe=bool((norms_err<=nt).all() and r<=radius and d<=drift)
        return dict(sphere_corridor_met=bool((norms_err<=nt).all()),norm_errors=norms_err.tolist(),
                    radius_met=r<=radius,protected_drift_met=d<=drift,
                    radius=r,protected_drift=d,min_margin=float(mm.min()),max_shortfall=float(max(0.,margin-mm.min())),
                    all_pairwise_met=bool((mm>=margin).all()),verified=bool(safe and (mm>=margin).all()),safe=safe)
    baseline=verify(original);best=original.copy();bmet=baseline;proposals=0
    # Start with the protected linear relaxation; iterate tangent-restricted
    # corrections where needed. Retraction uses measured source radii and
    # immutable protected components, never unit-normalizes trained weights.
    for i in range(outer_steps+1):
        if bmet['verified']:break
        current=best.astype(np.float64);free=_project(current,Q)
        unit=np.divide(free,np.linalg.norm(free,axis=1)[:,None],out=np.zeros_like(free),
                       where=np.linalg.norm(free,axis=1)[:,None]>1e-15)
        local=[A if i==0 else A-(A@unit[j])[:,None]*unit[j] for j in range(2)]
        for j in range(2):
            if free_norm[j]<=1e-12:local[j]=np.zeros_like(A)
        gram=local[0]@local[0].T+local[1]@local[1].T
        a=_dual(gram,margin-signed@(current[0]-current[1])+1e-6,sweeps)
        step=np.stack([a@local[0],-a@local[1]])
        changed=False
        for scale in (1.,.5,.25,.125,1.5,2.):
            proposed=best.copy()
            for j in range(2):
                if not np.any(step[j]) or free_norm[j]<=1e-12:continue
                v=_project(current[j]+scale*step[j],Q);n=float(np.linalg.norm(v))
                if n>1e-15:proposed[j]=(fixed[j]+free_norm[j]*v/n).astype(w.dtype)
            met=verify(proposed);proposals+=1
            if met['safe'] and (met['max_shortfall'],met['radius']) < (bmet['max_shortfall'],bmet['radius']):
                best,bmet=proposed,met;changed=True
        if not changed:break
    if bmet['verified'] and witness['radius_infeasible_witness']:
        raise RuntimeError('Contradictory numerical source sphere certificate')
    detached=w.copy();detached[:,columns]=best.T
    unchanged=np.array_equal(np.delete(detached,columns,axis=1),np.delete(w,columns,axis=1))
    if not unchanged:raise RuntimeError('Unexpected detached frozen column write')
    status=('VERIFIED_TRAIN_PAIRWISE_SOURCE_SPHERE' if bmet['verified'] else
            'NUMERICAL_RADIUS_INFEASIBLE_WITNESS' if witness['radius_infeasible_witness'] else 'INCONCLUSIVE')
    report=dict(status=status,train_rows=len(x),source_norms=norms.tolist(),source_norm_tolerances=nt.tolist(),
                protected_rank=Q.shape[1],declared_radius=radius,declared_protected_drift=drift,margin=margin,
                baseline=baseline,diagnostic_best=bmet,witness=witness,proposals=proposals,
                source_sha256=hashlib.sha256(w.tobytes()).hexdigest(),
                detached_candidate_sha256=hashlib.sha256(detached.tobytes()).hexdigest(),
                baseline_full_scan=score_roles(x,y,w,columns,margin),
                detached_train_full_scan=score_roles(x,y,detached,columns,margin),
                other_columns_exact=True,release_permitted=False,global_sphere_optimality_proven=False)
    return report,detached if bmet['verified'] else None
