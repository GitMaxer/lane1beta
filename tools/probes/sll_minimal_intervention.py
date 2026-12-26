"""Offline RF-NL minimum-intervention proposal on native SLL unit columns.

The linear, protected relaxation provides a numerical lower bound on the
minimum final Frobenius delta. A sphere-aware search may produce a feasible
upper bound, checked *after* casting to the source dtype. No claim of global
optimality on the nonconvex sphere, native generation, transfer or retention.
Only selected columns are returned; this is not a native slot/bundle writer.
"""
from __future__ import annotations

import hashlib
import math
import numpy as np
from tools.probes.sll_margin_certificate import _Problem, margin_infeasibility_witness


# Same source/final norm corridor as projector_tangent_step; not a new rule.
_NORM_RTOL, _NORM_ATOL = 2e-4, 2e-5


def _project(x, q):
    return x if q is None else x - (x @ q) @ q.T


def _gram(problem, xp, active, unit=None):
    """Sum small per-column Grams, never materialize [M,D,V] Jacobian."""
    m = len(xp)
    k = np.zeros((m,m),dtype=np.float64)
    for c in np.flatnonzero(active):
        rows = np.flatnonzero((problem.y==c)|(problem.z==c))
        sign = np.where(problem.y[rows]==c,1.,-1.)
        local = xp[rows]*sign[:,None]
        if unit is not None:
            u = unit[c]
            local = local - (local@u)[:,None]*u
        k[np.ix_(rows,rows)] += local @ local.T
    if not np.isfinite(k).all():
        raise ValueError('Nonfinite compact Gram')
    return k


def _dual(k, deficit, sweeps):
    """Bounded Hildreth coordinate ascent for the convex margin relaxation."""
    a = np.zeros(len(deficit),dtype=np.float64)
    ka = np.zeros_like(a)
    diag = k.diagonal()
    floor = max(1e-30, float(diag.max())*1e-15)
    for _ in range(sweeps):
        max_step = 0.
        for i in range(len(a)):
            if diag[i] <= floor:
                continue
            step = max(0.,min(1e8,a[i]+(deficit[i]-ka[i])/diag[i]))-a[i]
            if step:
                a[i]+=step;ka+=step*k[:,i]
                max_step=max(max_step,abs(step))
        if max_step<=1e-11:
            break
    return a


def _lower_bound(problem, coefficients):
    # Weak duality holds for ANY nonnegative coefficients, regardless of
    # solver convergence. A nonzero allowed protection drift is accounted for.
    raw=problem.aggregate(coefficients)
    projected=_project(raw,problem.q)
    rhs=float(coefficients@problem.deficit)
    if problem.q is not None:
        rhs-=problem.epsilon*np.linalg.norm(raw@problem.q)
    # Pythagorean split is not needed: complete the square with projected G.
    # Delta dot (G-G_perp) <= epsilon * ||GQ||; always retain plain bound too.
    raw_sq=float(np.sum(raw*raw)); projected_sq=float(np.sum(projected*projected))
    raw_rhs=float(coefficients@problem.deficit)
    dual=max(0.,2*raw_rhs-raw_sq,2*rhs-projected_sq)
    scale=max(1.,abs(2*raw_rhs),abs(2*rhs),raw_sq,projected_sq,
              float(coefficients@np.abs(problem.deficit)))
    if not math.isfinite(dual) or not math.isfinite(scale):
        raise ValueError('Nonfinite dual lower bound')
    return math.sqrt(max(0.,dual-1e-8*scale))


def _native_problem(features, projector, position, target, foil, required_margin,
                    radius, mutable_columns, protected_basis, protected_radius):
    w=np.asarray(projector)
    if w.dtype not in (np.dtype('float32'),np.dtype('float64')):
        raise ValueError('Minimal intervention requires native float32 or float64 projector')
    p=_Problem(features,w,position,target,foil,required_margin,radius,mutable_columns,
               None,protected_basis,protected_radius)
    source=w[:,p.cols].T.copy()
    norm=np.linalg.norm(p.w,axis=1)
    nonzero=norm>0
    if not np.isclose(norm[nonzero],1.,rtol=_NORM_RTOL,atol=_NORM_ATOL).all():
        raise ValueError('Source selected columns must have native zero/unit norms')
    p.mutable=p.mutable&nonzero  # Zero native columns may never be awakened.
    return p,source


def _verify(problem, source, values):
    """Verify native-dtype values independently of the search and retraction."""
    v=np.asarray(values)
    if v.shape!=source.shape or v.dtype!=source.dtype or not np.isfinite(v).all():
        raise ValueError('Candidate shape/dtype/finite contract violated')
    if v[~problem.mutable].tobytes()!=source[~problem.mutable].tobytes():
        raise ValueError('Frozen or zero column changed')
    c=v.astype(np.float64);delta=c-problem.w
    norm=np.linalg.norm(c,axis=1)
    unit=bool(np.isclose(norm[problem.mutable],1.,rtol=_NORM_RTOL,atol=_NORM_ATOL).all())
    radius=float(np.linalg.norm(delta))
    drift=0. if problem.q is None else float(np.linalg.norm(delta@problem.q))
    margins=np.einsum('ij,ij->i',problem.x,c[problem.y]-c[problem.z])
    if not np.isfinite(margins).all() or not math.isfinite(radius) or not math.isfinite(drift):
        raise ValueError('Nonfinite final verification')
    slack=margins-problem.required
    satisfied=bool((slack>=0).all())
    budget=radius<=problem.radius
    protect=problem.q is None or drift<=problem.epsilon
    return {'verified':bool(unit and budget and protect and satisfied),
            'norm_corridor_met':unit,'budget_met':bool(budget),'protection_met':bool(protect),
            'all_declared_margins_met':satisfied,'final_margins':margins.tolist(),
            'min_margin_slack':float(slack.min()),'max_shortfall':float(max(0.,-slack.min())),
            'final_delta_frobenius':radius,'protected_drift_frobenius':drift,
            'changed_columns':int(np.count_nonzero(np.any(delta!=0,axis=1))),
            'arithmetic':'FP64 on source-dtype rounded weights; not native CUDA logits'}


def verify_minimal_intervention(features, projector, position, target, foil,
        required_margin, *, radius, candidate_columns, candidate_values,
        mutable_columns=None, protected_basis=None, protected_radius=None):
    """Independent frozen-feature verification of compact [D,C] patch values."""
    p,source=_native_problem(features,projector,position,target,foil,required_margin,
        radius,mutable_columns,protected_basis,protected_radius)
    cols=np.asarray(candidate_columns)
    if cols.dtype.kind not in 'iu' or not np.array_equal(cols,p.cols):
        raise ValueError('Candidate column order does not match declared margin constraints')
    return _verify(p,source,np.asarray(candidate_values).T)


def minimal_intervention(features, projector, position, target, foil, required_margin,
        *, radius, mutable_columns=None, protected_basis=None, protected_radius=None,
        sweeps=64, outer_steps=8):
    """Search with no source mutation. Return a compact patch only if verified.

    Exact protection is attempted geometrically; protected_radius is the
    explicit final numerical drift budget, not an assurance of retention.
    The lower bound relaxes unit norms and includes allowed protection drift.
    Upper bound is a verified feasible proposal, not necessarily optimal.
    """
    if type(sweeps) is not int or not 1<=sweeps<=256 or type(outer_steps) is not int or not 0<=outer_steps<=32:
        raise ValueError('Invalid bounded solver iteration budget')
    p,source=_native_problem(features,projector,position,target,foil,required_margin,
        radius,mutable_columns,protected_basis,protected_radius)
    xp=_project(p.x,p.q)
    # Baseline protected component stays fixed throughout the search. Work on
    # the free sphere per column, not global normalize(W+Delta), which would
    # generally change protected logits.
    free=_project(p.w,p.q)
    fixed=p.w-free
    free_norm=np.linalg.norm(free,axis=1)
    sphere=np.sqrt(np.maximum(0.,1.-np.sum(fixed*fixed,axis=1)))
    active=p.mutable&(free_norm>1e-12)&(sphere>1e-12)
    blocked=int(np.count_nonzero(p.mutable&~active))
    base=_verify(p,source,source)
    report={'status':'INCONCLUSIVE','constraints':len(p.required),'selected_columns':len(p.cols),
            'mutable_nonzero_columns':int(p.mutable.sum()),'sphere_search_blocked_columns':blocked,
            'requested_radius':p.radius,'requested_protected_radius':p.epsilon,
            'baseline':base,'candidate':None,'minimum_delta_lower_bound':0.,
            'minimum_delta_upper_bound':None,'optimality_gap':None,'search_proposals':0,
            'global_sphere_optimality_proven':False,'native_ticks':0,'release_permitted':False}
    if base['verified']:
        report.update(status='ALREADY_SATISFIED',minimum_delta_upper_bound=0.,optimality_gap=0.)
        return report
    # Use the *larger* linear feasible set to obtain a global lower bound;
    # a tangent-restricted lower bound would not be sound for finite steps.
    k=_gram(p,xp,p.mutable)
    a=_dual(k,p.deficit,sweeps)
    lb=_lower_bound(p,a)
    report['minimum_delta_lower_bound']=lb
    report['relaxation_dual_coefficients']=a.tolist()
    if lb>p.radius+1e-9*max(1.,p.radius,lb):
        report['status']='NUMERICAL_BUDGET_INFEASIBLE'
        return report
    # Tiny margin cushion helps survive source-dtype rounding, but never
    # relaxes a declared margin or final radius in independent verification.
    guard=8*np.finfo(source.dtype).eps*np.maximum(1.,np.linalg.norm(p.x,axis=1)+np.abs(p.required))
    best=None; best_metrics=None
    current=source.copy(); current_metrics=base

    def propose(start,step,scale):
        nonlocal best,best_metrics,current,current_metrics
        out=start.copy(); v=start.astype(np.float64)
        # Do not silently normalize untouched/frozen columns.
        want=active&np.any(step!=0,axis=1)
        u=_project(v+scale*step,p.q)
        n=np.linalg.norm(u,axis=1)
        if np.any(want&(n<=1e-15)) or not np.isfinite(n).all():
            return None
        out[want]=(fixed[want]+sphere[want,None]*u[want]/n[want,None]).astype(source.dtype)
        report['search_proposals']+=1
        metrics=_verify(p,source,out)
        if metrics['verified'] and (best is None or metrics['final_delta_frobenius']<best_metrics['final_delta_frobenius']):
            best,best_metrics=out,metrics
        if (metrics['budget_met'] and metrics['protection_met'] and metrics['norm_corridor_met'] and
                (metrics['max_shortfall'],metrics['final_delta_frobenius']) <
                (current_metrics['max_shortfall'],current_metrics['final_delta_frobenius'])):
            current,current_metrics=out,metrics
        return metrics

    # Try convex-relaxation correction on the free sphere first.
    relaxed=_project(p.aggregate(a),p.q);relaxed[~active]=0
    for scale in (1.,1.25,2.,.5,.25,.125):
        propose(source,relaxed,scale)
    for _ in range(outer_steps):
        if best is not None:
            break
        u=_project(current.astype(np.float64),p.q)
        n=np.linalg.norm(u,axis=1)
        unit=np.divide(u,n[:,None],out=np.zeros_like(u),where=n[:,None]>0)
        k=_gram(p,xp,active,unit)
        remaining=p.required-np.asarray(current_metrics['final_margins'])+guard
        alpha=_dual(k,remaining,sweeps)
        step=_project(p.aggregate(alpha),p.q)
        step-=np.sum(step*unit,axis=1)[:,None]*unit;step[~active]=0
        old=current
        for scale in (1.,1.25,2.,.5,.25,.125):
            propose(old,step,scale)
        if current is old:
            break
    if best is None:
        report['best_partial_metrics']=current_metrics
        # Linear dual can stall on exactly contradictory/zero Jacobians. Use
        # the previous independent support certificate; account for native
        # norm tolerance instead of assuming mathematically exact unit norms.
        witness=margin_infeasibility_witness(p.x,source.T,np.arange(len(p.x)),p.y,p.z,
            p.required,radius=p.radius,mutable_columns=p.mutable,
            column_norm_cap=1.+_NORM_RTOL+_NORM_ATOL,protected_basis=p.q,
            protected_radius=p.epsilon,iterations=min(sweeps,64))
        report['infeasibility_witness']=witness
        if witness['status']=='NUMERICAL_INFEASIBILITY_WITNESS':
            report['status']='NUMERICAL_CONSTRAINT_INFEASIBLE'
        return report
    # Tighten along one feasible sphere-retracted segment. Each accepted
    # point is independently verified; bisection need not establish the
    # globally smallest feasible fraction (feasibility can be nonmonotone).
    segment=best.astype(np.float64)-p.w
    lo,hi=0.,1.
    for _ in range(16):
        frac=(lo+hi)/2
        met=propose(source,segment,frac)
        if met is not None and met['verified']:
            hi=frac
        else:
            lo=frac
    upper=best_metrics['final_delta_frobenius']
    # A numerical lower bound must not exceed an explicitly feasible upper.
    # Fail closed if our weak-duality implementation or arithmetic disagrees.
    if lb>upper+1e-8*max(1.,lb,upper):
        raise RuntimeError('Relaxation bound contradicts verified proposal')
    values=np.ascontiguousarray(best.T)
    report.update(status='VERIFIED_FROZEN_FEATURE_CANDIDATE',minimum_delta_upper_bound=upper,
        optimality_gap=max(0.,upper-lb),verification=best_metrics,
        candidate={'column_indices':p.cols.tolist(),'values':values,
                   'dtype':str(values.dtype),'sha256':hashlib.sha256(values.tobytes()).hexdigest()})
    return report


def solve_native_capture_minimal(core,batch,capture_receipt,requests,*,anchor_path,anchor_receipt,
        radius,mutable_columns=None,protected_basis=None,protected_radius=None,sweeps=64,outer_steps=8):
    """Read-only verified capture bridge. Patches are not accepted native bundles.

    Request format is the same as diagnose_native_capture. A missing event
    suppresses constructive patch output for the incomplete request set.
    """
    from tools.probes.sll_margin_certificate import _native_capture_probe
    return _native_capture_probe(core,batch,capture_receipt,requests,anchor_path=anchor_path,
        anchor_receipt=anchor_receipt,radius=radius,mutable_columns=mutable_columns,
        protected_basis=protected_basis,protected_radius=protected_radius,
        solver=minimal_intervention,solver_options={'sweeps':sweeps,'outer_steps':outer_steps},
        result_key='intervention',preserve_dtype=True)
