"""Frozen native decoder geometry. No writes, no external inference decoder."""
from __future__ import annotations

import math
import hashlib
import numpy as np
from tools.probes.sll_margin_certificate import _Problem, margin_infeasibility_witness
from tools.probes.sll_minimal_intervention import _gram, _dual, _lower_bound, _project

_MAX_CELLS=1_000_000
_MAX_ABS=1e12


def _bounded_real(value,name):
    a=np.asarray(value)
    if a.dtype.kind not in 'iuf' or a.size>_MAX_CELLS:
        raise ValueError(f'Invalid bounded real {name}')
    a=a.astype(np.float64,copy=False)
    if not np.isfinite(a).all() or (a.size and np.max(np.abs(a))>_MAX_ABS):
        raise ValueError(f'{name} outside finite diagnostic domain')
    return a


def _budget(value,name,positive=False):
    if (isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,float,np.number))
        or isinstance(value,(complex,np.complexfloating))):
        raise ValueError(f'Invalid {name}')
    v=float(value)
    if not math.isfinite(v) or not 0<=v<=_MAX_ABS or (positive and v==0):
        raise ValueError(f'Invalid {name}')
    return v


def directional_bound(stop, go, w, eos, cont, *, margin, radius):
    """Necessary condition for both opposite pairwise raw margins.

    Use actual measured source norms. Online rank-one plasticity does not
    enforce a unit-column corridor. Bound any final Frobenius displacement
    by its declared radius, without normalizing the source.
    Neither condition proves sufficiency or full-vocabulary correctness.
    """
    s=_bounded_real(stop,'stop coordinates')
    g=_bounded_real(go,'go coordinates')
    W=_bounded_real(w,'projector')
    margin=_budget(margin,'margin',True); radius=_budget(radius,'radius')
    if (W.ndim!=2 or s.shape!=(W.shape[0],) or g.shape!=s.shape
        or not all(np.isfinite(a).all() for a in (s,g,W))
        or type(eos) is not int or type(cont) is not int or eos==cont
        or not 0<=min(eos,cont)<=max(eos,cont)<W.shape[1]
        or not math.isfinite(margin) or margin<=0 or not math.isfinite(radius) or radius<0):
        raise ValueError('Invalid native directional geometry')
    norms=np.linalg.norm(W[:,[eos,cont]],axis=0)
    d=s-g; length=float(np.linalg.norm(d));v=W[:,eos]-W[:,cont]
    a=float(s@v); b=float(-g@v); separation=a+b
    source_bound=float(norms.sum()*length)
    radius_bound=separation+radius*math.sqrt(2)*length
    bound=radius_bound
    tol=1e-8*max(1.,abs(bound),2*margin)
    return dict(feature_l2=length,exact_collision=bool(np.array_equal(s,g)),source_column_norms=norms.tolist(),
        source_norm_bound=source_bound,radius_bound=radius_bound,
        stop_pairwise_margin=a,go_pairwise_margin=b,required_sum=2*margin,
        impossible_with_source_norms=source_bound<2*margin-tol,
        impossible_at_radius=bound<2*margin-tol,currently_both_pairwise_met=min(a,b)>=margin,
        sufficient=False,full_vocabulary_verified=False)


def protection_basis(rows,d):
    """Orthonormal span of observed *training prefix* rows only."""
    if type(d) is not int or not 1<=d<=_MAX_CELLS:
        raise ValueError('Invalid protected coordinate width')
    a=_bounded_real(rows,'protected rows')
    if a.size==0:return np.empty((d,0),dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=d or not np.isfinite(a).all():raise ValueError('Invalid prefix rows')
    _,sv,vt=np.linalg.svd(a,full_matrices=False)
    rank=int(np.count_nonzero(sv>max(a.shape)*np.finfo(float).eps*sv[0])) if sv.size else 0
    return vt[:rank].T.copy()


def frozen_fit(w, fit, protected, heldout, *, margin=.05,radius=2.,protect=True):
    """Fit on complete eventful training pairs only, check heldout independently.

    Each group contains (pair_id, stop_row, go_row, eos_col, continuation_col).
    No candidate arrays are returned or installed. Missing pairs remain missing
    and cannot be used to claim overall success.
    """
    W=np.asarray(w)
    if W.ndim!=2 or W.shape[0]<1 or W.shape[1]<2 or W.size>_MAX_CELLS or W.dtype not in (np.dtype('float32'),np.dtype('float64')) or not np.isfinite(W).all() or np.max(np.abs(W))>_MAX_ABS:
        raise ValueError('Invalid source projector')
    # Guarantee disjoint IDs across fit and evaluation partitions.
    if type(protect) is not bool:
        raise ValueError('Protection policy must be explicit')
    if not isinstance(fit,(list,tuple)) or not isinstance(heldout,(list,tuple)):
        raise ValueError('Bounded explicit pair manifests required')
    fit=tuple(fit); heldout=tuple(heldout)
    if (max(len(fit),len(heldout))*2*max(W.shape)>_MAX_CELLS
        or len(fit)*2*(W.shape[1]-1)>1024):
        raise ValueError('Dense diagnostic budget exceeded')
    for row in fit+heldout:
        if not isinstance(row,(list,tuple)) or len(row)!=5 or not isinstance(row[0],str) or not row[0]:
            raise ValueError('Malformed explicit pair identity')
    all_ids=[r[0] for r in fit+heldout]
    if len(set(all_ids))!=len(all_ids):raise ValueError('Fit and holdout overlap')
    margin=_budget(margin,'margin',True); radius=_budget(radius,'radius')
    def complete(group):
        x=[];y=[];ids=[]
        for p,s,g,e,c in group:
            if s is None or g is None:continue
            s=_bounded_real(s,'stop coordinates');g=_bounded_real(g,'go coordinates')
            if (s.shape!=(W.shape[0],) or g.shape!=(W.shape[0],)
               or type(e) is not int or type(c) is not int or e==c
               or not 0<=min(e,c)<=max(e,c)<W.shape[1]):raise ValueError('Malformed eventful pair')
            x.extend((s,g));y.extend((e,c));ids.append(p)
        return np.asarray(x).reshape(-1,W.shape[0]),np.asarray(y,dtype=np.intp),ids
    X,Y,ids=complete(fit);H,T,hids=complete(heldout)
    q=protection_basis(protected,W.shape[0]) if protect else np.empty((W.shape[0],0))
    eps=1e-5 if q.shape[1] else None
    basis=q if q.shape[1] else None
    # Explicit dense small-fixture full scan; not the sphere-specific RF-NL
    # solver. Native online SGD does not retract to unit columns.
    def audit(x,y,pair_ids,total,candidate):
        if not len(x):return dict(pairs_total=total,pairs_eventful=0,both_passed=0,rows=None)
        score=x.astype(np.float64)@candidate.astype(np.float64)
        if not np.isfinite(score).all():raise ValueError('Nonfinite full-vocabulary audit')
        target=score[np.arange(len(y)),y].copy()
        score[np.arange(len(y)),y]=-np.inf
        rivals=score.argmax(1);margins=target-score[np.arange(len(y)),rivals]
        guard=1e-7*np.maximum(1.,np.abs(target)+np.abs(score[np.arange(len(y)),rivals]))
        passed=margins>=margin+guard
        return dict(pairs_total=total,pairs_eventful=len(pair_ids),pair_ids=pair_ids,
                    both_passed=int(np.count_nonzero(passed[::2]&passed[1::2])),
                    rows=dict(margins=margins.tolist(),row_passed=passed.tolist(),
                              strongest_foil_columns=rivals.tolist(),guard=guard.tolist()))
    baseline=audit(H,T,hids,len(heldout),W)
    result=dict(margin=margin,radius=radius,protected_rank=q.shape[1],protected=protect,
                train_total=len(fit),train_eventful=len(ids),holdout_baseline=baseline,
                fit_status='ABSTAIN_INCOMPLETE_TRAIN',candidate_holdout=None,release_permitted=False)
    if len(ids)!=len(fit) or not ids:return result
    if len(X)*(W.shape[1]-1)>1024 or W.size>1_000_000:raise ValueError('Dense diagnostic budget exceeded')
    rows=np.repeat(np.arange(len(X)),W.shape[1]-1)
    target=Y[rows];foil=np.concatenate([np.delete(np.arange(W.shape[1]),y) for y in Y])
    # Original constraints for independent witness/lower bound; numerical
    # search adds a small guard but never certifies infeasibility from it.
    args=(X,W,rows,target,foil)
    p=_Problem(*args,margin,radius,None,None,basis,eps)
    xp=_project(p.x,basis);K=_gram(p,xp,p.mutable)
    a=_dual(K,p.deficit+1e-5,256)
    lb=_lower_bound(p,a)
    delta=_project(p.aggregate(a),basis).T
    candidate=(W.astype(np.float64)+delta).astype(W.dtype)
    actual=candidate.astype(np.float64)-W.astype(np.float64)
    norm=float(np.linalg.norm(actual));drift=float(np.linalg.norm(q.T@actual)) if basis is not None else 0.
    train_audit=audit(X,Y,ids,len(fit),candidate)
    verified=bool(norm<=radius and (eps is None or drift<=eps) and train_audit['both_passed']==len(fit))
    result['solver']=dict(geometry='unconstrained online linear projector; final Frobenius radius',constraints=len(rows),
        minimum_delta_lower_bound=lb,proposed_final_delta=norm,proposed_protected_drift=drift,
        protected_radius=eps,verified_training_all_registered_columns=verified,
        proposal_train_audit=train_audit,search_dual_coefficients=a.tolist())
    if verified:
        if lb>norm+1e-8*max(1.,norm):raise RuntimeError('Relaxation lower bound contradicts verified proposal')
        result.update(fit_status='VERIFIED_LINEAR_FROZEN_CANDIDATE',candidate_train=train_audit,
                      candidate_holdout=audit(H,T,hids,len(heldout),candidate),
                      candidate_sha256=hashlib.sha256(candidate.tobytes()).hexdigest())
    else:
        witness=margin_infeasibility_witness(*args,margin,radius=radius,protected_basis=basis,protected_radius=eps)
        result['solver']['certificate']=witness
        result['fit_status']='NUMERICAL_INFEASIBILITY_WITNESS' if witness['status']=='NUMERICAL_INFEASIBILITY_WITNESS' else 'INCONCLUSIVE'
    return result
