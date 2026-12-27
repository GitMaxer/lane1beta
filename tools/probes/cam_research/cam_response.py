"""CAM-Dynamics D11/P0-A: detached diagnostic response atlas.

These are mathematical/operator or caller-attested finite-intervention probes,
not native Flat derivatives, an inference policy, or release permission. No
runtime owners are constructed, patched, or ticked by this module by default.
The matched probe accepts only a caller-created detached owner and verifies
exact equality of the caller's serialized state after each measurement.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from typing import Callable

import numpy as np

_MAX_CELLS = 2_000_000
_MAX_WORK = 120_000_000


def _real(a, name, ndim=None):
    raw = np.asarray(a)
    if raw.dtype.kind not in "iuf" or (ndim is not None and raw.ndim != ndim):
        raise ValueError(f"{name} must be a real numeric array of the requested rank")
    if raw.size > _MAX_CELLS:
        raise ValueError(f"{name} exceeds diagnostic cell budget")
    with np.errstate(over="ignore", invalid="ignore"):
        x = raw.astype(np.float64, copy=True)
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must contain finite values")
    return x


def _integer_array(a, name, shape=None):
    x = np.asarray(a)
    if x.dtype.kind not in "iu" or (shape is not None and x.shape != shape):
        raise ValueError(f"{name} must contain exact integers of the requested shape")
    return x.copy()


def _integer(n, name, low, high):
    if type(n) is not int or not low <= n <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return n


def _scalar(v, name, low, high, *, low_open=False):
    if (type(v) not in (int, float) or not math.isfinite(v) or
            not ((low < v if low_open else low <= v) and v <= high)):
        raise ValueError(f"invalid {name}")
    return float(v)


def _boolean_mask(value, shape, name, *, default=None):
    if value is None and default is not None:
        return np.full(shape, default, dtype=bool)
    mask = np.asarray(value)
    if mask.dtype.kind != "b" or mask.shape != shape:
        raise ValueError(f"{name} must be a boolean array of shape {shape}")
    return mask.copy()


def _finite(x, name):
    if not np.isfinite(x).all():
        raise ValueError(f"{name} is not representable in FP64")
    return x


def _mm(a, b, name):
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        return _finite(a @ b, name)


def _norm(x):
    """Scaled Euclidean/Frobenius norm; reject nonrepresentable nonzero norm."""
    if not x.size:
        return 0.0
    if not np.isfinite(x).all():
        raise ValueError("unrepresentable magnitude")
    scale = float(np.max(np.abs(x)))
    if scale == 0:
        return 0.0
    with np.errstate(over="ignore", under="ignore"):
        n = float(np.linalg.norm(x / scale) * scale)
    if not math.isfinite(n) or n == 0:
        raise ValueError("unrepresentable magnitude")
    return n


def _singular_values(a):
    if not a.size:
        return np.empty(0)
    scale = float(np.max(np.abs(a)))
    if scale == 0:
        return np.zeros(min(a.shape))
    try:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            vals = np.linalg.svd(a / scale, compute_uv=False) * scale
    except np.linalg.LinAlgError as e:
        raise ValueError("singular values could not be calculated") from e
    return _finite(vals, "singular values")


def _operator_norm(a):
    s = _singular_values(a)
    return float(s[0]) if len(s) else 0.0


def _rank_summary(matrix, rank_rtol):
    sv = _singular_values(matrix)
    threshold = float(sv[0] * rank_rtol) if len(sv) else 0.
    return {"singular_values": sv.tolist(), "relative_rank_tolerance": rank_rtol,
            "absolute_rank_threshold": threshold,
            "rank": int(np.count_nonzero(sv > threshold))}


def _geometry(A, B, C):
    if A.shape[0] == 0 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be nonempty and square")
    n = A.shape[0]
    if B.shape[0] != n or B.shape[1] == 0 or C.shape[1] != n or C.shape[0] == 0:
        raise ValueError("B and C must have compatible nonempty input/output dimensions")
    return n, B.shape[1], C.shape[0]


def _atlas_summary(reach, observe, gains, rank_rtol):
    return {"controllability_matrix": reach.tolist(),
            "observability_matrix": observe.tolist(),
            "controllability_gramian": _mm(reach, reach.T, "controllability Gramian").tolist(),
            "observability_gramian": _mm(observe.T, observe, "observability Gramian").tolist(),
            "controllability": _rank_summary(reach, rank_rtol),
            "observability": _rank_summary(observe, rank_rtol),
            "initial_state_gain_by_tick": gains,
            "peak_initial_state_gain": max(gains),
            "peak_initial_state_gain_tick": int(np.argmax(gains)),
            "diagnosis_only": True, "native_equivalence_claimed": False,
            "release_permitted": False}


def finite_time_lti(A, B, C, *, horizon, rank_rtol=1e-10):
    """Finite-window LTI atlas for x[t+1]=A x[t]+B u[t], y[t]=C x[t].

    Reachability uses [B, AB, ..., A**(H-1)B], observability uses the
    initial-state outputs at ticks 0,...,H-1. Markov outputs k=0,...,H-1
    correspond to a pulse u[0] and observations y[k+1]. Induced Euclidean
    state gains include tick H; asymptotic stability does not imply small gain.
    """
    H = _integer(horizon, "horizon", 1, 128)
    rtol = _scalar(rank_rtol, "rank tolerance", 1e-15, .1)
    a, b, c = (_real(v, s, 2) for v, s in ((A,"A"),(B,"B"),(C,"C")))
    n,m,p = _geometry(a,b,c)
    if H*n*(m+p) + H*p*m > _MAX_CELLS or H*n*n*(n+m+p) + H*n*m*p > _MAX_WORK:
        raise ValueError("LTI response exceeds diagnostic work budget")
    phi = np.eye(n); reach=[]; obs=[]; impulse=[]; gains=[1.]
    for _ in range(H):
        rb = _mm(phi,b,"reachability block")
        reach.append(rb)
        obs.append(_mm(c,phi,"observability block"))
        impulse.append(_mm(c,rb,"Markov output").tolist())
        phi = _mm(a,phi,"transition product")
        gains.append(_operator_norm(phi))
    report = _atlas_summary(np.concatenate(reach,axis=1),np.concatenate(obs,axis=0),gains,rtol)
    try:
        ev = np.linalg.eigvals(a)
    except np.linalg.LinAlgError as e:
        raise ValueError("eigenvalues could not be calculated") from e
    rho = float(np.max(np.abs(ev)))
    if not math.isfinite(rho):
        raise ValueError("spectral radius is not representable")
    report.update(horizon=H, kind="finite_time_LTI", spectral_radius=rho,
                  asymptotically_stable_linear=(rho<1),
                  nonnormal_commutator_norm=_norm(_mm(a,a.T,"AA^T")-_mm(a.T,a,"A^TA")),
                  markov_outputs=impulse,
                  reachability_order="reverse_input_time_B_AB_...",
                  observability_ticks=list(range(H)), markov_output_ticks=list(range(1,H+1)))
    return report


def finite_time_ltv(A_steps, B_steps, C_steps, *, rank_rtol=1e-10):
    """Finite-window time-varying x[t+1]=A[t]x[t]+B[t]u[t], y[t]=C[t]x[t].

    A is [H,n,n]; B may be [H,n,m] or one constant [n,m]; C may be
    [H+1,p,n] or constant [p,n]. Wc is endpoint reachability (chronological
    input order); Wo observes initial-state output at ticks 0,...,H-1,
    matching LTI. markov_grid[t][j] maps pulse input j to output at t>j;
    None denotes a pre-input/unavailable block, not a measured zero.
    """
    rtol = _scalar(rank_rtol, "rank tolerance", 1e-15, .1)
    a = _real(A_steps,"A_steps",3)
    H = _integer(len(a), "horizon", 1, 128)
    b = _real(B_steps,"B_steps"); c = _real(C_steps,"C_steps")
    if b.ndim==2:
        b=np.broadcast_to(b,(H,*b.shape))
    if c.ndim==2:
        c=np.broadcast_to(c,(H+1,*c.shape))
    if b.ndim!=3 or c.ndim!=3 or len(b)!=H or len(c)!=H+1:
        raise ValueError("B_steps/C_steps have incompatible time axes")
    n,m,p = _geometry(a[0],b[0],c[0])
    if a.shape!=(H,n,n) or b.shape!=(H,n,m) or c.shape!=(H+1,p,n):
        raise ValueError("time-varying dimensions must remain constant")
    if H*n*(m+p) + H*(H+1)//2*p*m > _MAX_CELLS or H*n*n*(n+p)+H*(H+1)//2*n*m*(n+p)>_MAX_WORK:
        raise ValueError("LTV response exceeds diagnostic work budget")
    phi=np.eye(n); reach=np.zeros((n,0)); obs=[]; grid=[]; gains=[1.]
    grid.append([None]*H)
    for t in range(H):
        obs.append(_mm(c[t],phi,"observability block"))
        reach=np.concatenate((_mm(a[t],reach,"past input reachability"),b[t]),axis=1)
        phi=_mm(a[t],phi,"initial-state transition product")
        gains.append(_operator_norm(phi))
        output=_mm(c[t+1],reach,"Markov output")
        grid.append([output[:,i*m:(i+1)*m].tolist() for i in range(t+1)]+[None]*(H-t-1))
    report=_atlas_summary(reach,np.concatenate(obs,axis=0),gains,rtol)
    report.update(kind="finite_time_LTV",horizon=H, markov_grid=grid,
                  observation_ticks=list(range(H)),reachability_order="chronological_input_time_0_to_H_minus_1",
                  spectral_radius=None,asymptotic_stability_claimed=False)
    return report


def temporal_cross_lag_gram(responses, *, observed, eventful=None):
    """Cosine response Gram across distinct [direction,lag,metric] observations.

    Missing exposure, observed silence, and eventful measured zero are three
    different statuses. Undefined similarities are None, never fabricated 0.
    """
    r=_real(responses,"responses",3)
    n,L,p=r.shape
    if not n or not L or not p or (n*L)**2>_MAX_CELLS or (n*L)**2*p>_MAX_WORK:
        raise ValueError("cross-lag geometry must be nonempty and bounded")
    exp=_boolean_mask(observed,(n,L),"observed")
    evt=exp.copy() if eventful is None else _boolean_mask(eventful,(n,L),"eventful")
    if np.any(evt&~exp):
        raise ValueError("an event cannot be asserted without an observation")
    flat=r.reshape(-1,p); valid=[]; statuses=[]; norms=[]; normalized=[]
    for x,e,v in zip(flat,exp.flat,evt.flat):
        if not e:
            status="missing"; norm=None
        elif not v:
            status="observed_no_event"; norm=None
        else:
            norm=_norm(x); status="valid" if norm else "observed_zero"
        statuses.append(status); norms.append(norm); valid.append(status=="valid")
        normalized.append(x/norm if status=="valid" else np.zeros_like(x))
    V=np.asarray(valid); Z=np.asarray(normalized)
    gram_values=np.clip(_mm(Z,Z.T,"normalized cross-lag similarities"),-1.,1.)
    gram=[[float(gram_values[i,j]) if V[i] and V[j] else None for j in range(len(V))]
          for i in range(len(V))]
    return {"direction_lag_order":[[i,t] for i in range(n) for t in range(L)],
            "statuses":statuses,"norms":norms,"valid_count":int(V.sum()),
            "eventful_mask_supplied":eventful is not None,
            "gram":gram,"ready":bool(V.any()),"diagnosis_only":True,
            "release_permitted":False}


@dataclass(frozen=True)
class ResponseObservation:
    """Explicit detached measurement. Values must be FP64-representable.

    A value at an unexposed tick is never used. Eventful indicates evidence
    exists, not necessarily a correct token. Ticks are exact physical labels.
    """
    ticks: object
    values: object
    exposed: object
    eventful: object


def _observation(value, ticks, width=None):
    if not isinstance(value,ResponseObservation):
        raise ValueError("observe must return ResponseObservation")
    t=_integer_array(value.ticks,"measurement ticks",ticks.shape)
    if not np.array_equal(t,ticks):
        raise ValueError("measurement ticks do not match declared protocol")
    arr=_real(value.values,"measured values",2)
    if len(arr)!=len(ticks) or not arr.shape[1] or (width is not None and arr.shape[1]!=width):
        raise ValueError("measurement width or tick count mismatch")
    exposed=_boolean_mask(value.exposed,(len(ticks),),"exposed")
    eventful=_boolean_mask(value.eventful,(len(ticks),),"eventful")
    if np.any(eventful&~exposed):
        raise ValueError("measurement event requires exposure")
    return arr,exposed,eventful


def matched_perturbation_response(anchor_bytes: bytes, *, make_detached_owner: Callable,
                                  snapshot_owner: Callable, restore_owner: Callable,
                                  observe: Callable, directions, step_sizes, ticks,
                                  protocol_sha256, detached_declared=False,
                                  two_radius=True):
    """Paired finite secants from caller-created, detached state copies.

    No live owner is supplied: make_detached_owner(anchor_bytes) must return
    a disposable object. snapshot_owner(owner)->bytes must cover the whole
    caller-declared protected state, restore_owner(owner,anchor_bytes) must
    restore it. observe(owner, perturbation)->ResponseObservation, where the
    perturbation is an independently copied signed input, not a target.
    Before and after EVERY arm, including exceptions, the snapshot must equal
    anchor_bytes byte-for-byte; mismatch raises, never returns success. This
    verifies the supplied serialization only; callback external side effects
    and completeness of the serialization remain caller responsibility.

    Returns empirical central secants, not derivatives. A non-event on any
    paired arm is reported, not used as eventful-response evidence. h/2 is a
    second matched intervention by default to expose radius dependence.
    """
    if detached_declared is not True or type(two_radius) is not bool:
        raise ValueError("explicit detached-owner attestation and boolean two_radius required")
    if type(anchor_bytes) is not bytes or not anchor_bytes:
        raise ValueError("nonempty exact serialized anchor bytes required")
    if (not isinstance(protocol_sha256,str) or len(protocol_sha256)!=64 or
            any(c not in "0123456789abcdef" for c in protocol_sha256)):
        raise ValueError("explicit lowercase protocol SHA256 required")
    if not all(callable(f) for f in (make_detached_owner,snapshot_owner,restore_owner,observe)):
        raise ValueError("detached owner callbacks must be callable")
    d=_real(directions,"directions",2); h=_real(step_sizes,"step sizes",1)
    if not 1<=len(d)<=128 or not d.shape[1] or h.shape!=(len(d),) or np.any(h<1e-8) or np.any(h>1.) or any(not math.isclose(_norm(v),1.,rel_tol=0.,abs_tol=1e-8) for v in d):
        raise ValueError("bounded finite unit directions and steps in [1e-8,1] required")
    ts=_integer_array(ticks,"ticks")
    if ts.ndim!=1 or not 1<=len(ts)<=512 or any(int(t)<0 for t in ts) or any(int(b)<=int(a) for a,b in zip(ts[:-1],ts[1:])):
        raise ValueError("strictly increasing nonnegative physical ticks required")
    anchor_hash=hashlib.sha256(anchor_bytes).hexdigest()
    owner=make_detached_owner(anchor_bytes)
    restored_arms=0
    def verify():
        actual=snapshot_owner(owner)
        if type(actual) is not bytes or actual!=anchor_bytes:
            raise RuntimeError("detached owner failed exact anchor verification")
    def run(v,width=None):
        nonlocal restored_arms
        try:
            restore_owner(owner,anchor_bytes)
            verify()
            result=_observation(observe(owner,v.copy()),ts,width)
        finally:
            restore_owner(owner,anchor_bytes)
            verify()
            restored_arms+=1
        return result
    # Verify factory did not silently construct an unmatched anchor.
    verify()
    base,be,bv=run(np.zeros(d.shape[1])); width=base.shape[1]
    if len(d)*len(ts)*width*(4 if two_radius else 2)>_MAX_CELLS:
        raise ValueError("paired response exceeds diagnostic cell budget")
    records=[]
    def rows_or_none(a,mask):
        return [v.tolist() if ok else None for v,ok in zip(a,mask)]
    for i,(direction,step) in enumerate(zip(d,h)):
        positive,pe,pv=run(direction*step,width); negative,ne,nv=run(-direction*step,width)
        exposed=be&pe&ne; event=exposed&bv&pv&nv
        with np.errstate(over="ignore",invalid="ignore",under="ignore"):
            sec=np.zeros_like(base); sec[exposed]=(positive[exposed]-negative[exposed])/(2*step)
        _finite(sec,"measured paired secant")
        entry={"direction_index":i,"direction":direction.tolist(),"step":float(step),
               "exposed":exposed.tolist(),"eventful_all_arms":event.tolist(),
               "eventful_change":(exposed&((pv!=nv)|(pv!=bv))).tolist(),
               "central_secants":rows_or_none(sec,exposed),
               "eventful_secants":rows_or_none(sec,event),
               "status_by_tick":["missing" if not ex else "event_mismatch" if change else "observed_no_event" if not ev else "observed_zero" if not _norm(s) else "valid" for ex,ev,change,s in zip(exposed,event,(pv!=nv)|(pv!=bv),sec)]}
        if two_radius:
            p2,e2,v2=run(direction*(step/2),width); n2,e3,v3=run(-direction*(step/2),width)
            common=exposed&e2&e3; events=event&common&v2&v3
            half=np.zeros_like(base); even=np.zeros_like(base)
            with np.errstate(over="ignore",invalid="ignore",under="ignore"):
                half[common]=(p2[common]-n2[common])/step
                even[exposed]=(positive[exposed]/2+negative[exposed]/2)-base[exposed]
            _finite(half,"half-radius secant"); _finite(even,"even displacement")
            entry.update(half_radius_exposed=common.tolist(),half_radius_eventful_all_arms=events.tolist(),
                         half_radius_eventful_change=(common&((v2!=v3)|(v2!=bv))).tolist(),
                         half_radius_secants=rows_or_none(half,common),
                         half_radius_eventful_secants=rows_or_none(half,events),
                         secant_disagreement_norm=[_norm(s-t) if ok else None for s,t,ok in zip(sec,half,common)],
                         even_displacement_norm=[_norm(v) if ok else None for v,ok in zip(even,exposed)])
        records.append(entry)
    verify()
    return {"kind":"matched_detached_finite_secants", "anchor_sha256":anchor_hash,
            "protocol_sha256":protocol_sha256,"ticks":[int(t) for t in ts],
            "baseline_values":rows_or_none(base,be),"baseline_exposed":be.tolist(),
            "baseline_eventful":bv.tolist(),"directions":records,
            "arms_restored":restored_arms,"caller_serialized_state_restored":True,
            "native_owner_identity_verified":False, "derivative_claimed":False,
            "diagnosis_only":True,"release_permitted":False}


def paired_margin_geometry(left, right, projector, left_target_cols, right_target_cols, *,
                           left_eventful, right_eventful, left_exposed=None, right_exposed=None,
                           required_margin=.1, column_norm_cap=1.):
    """Offline paired linear-decoder geometry, like paired_margin_ceiling.

    Pair labels must be supplied by an independent experiment; they index
    projector columns, never native token IDs. Opposing margins m_a,m_b
    satisfy min(m_a,m_b) <= R ||a-b|| when both target columns are capped at
    R. Necessary condition only; no training or inference behavior is changed.
    Missing and eventless pairs are not classified as feature collisions.
    """
    required=_scalar(required_margin,"required margin",0.,1e12,low_open=True)
    cap=_scalar(column_norm_cap,"column norm cap",0.,1e12,low_open=True)
    a=_real(left,"left features",2); b=_real(right,"right features",2)
    # Native SLL 516 x 50257 is larger than a small response matrix. Avoid a
    # full FP64 projector clone; validate finite source bytes in bounded
    # column batches, then convert only the selected columns.
    w=np.asarray(projector)
    if w.dtype.kind not in "iuf" or w.ndim!=2 or w.size>32_000_000:
        raise ValueError("finite bounded real projector required")
    if a.shape!=b.shape or not a.shape[1] or w.shape[0]!=a.shape[1] or w.shape[1]<2:
        raise ValueError("matched feature and projector dimensions required")
    for start in range(0,w.shape[1], max(1,_MAX_CELLS//w.shape[0])):
        if not np.isfinite(w[:,start:start+max(1,_MAX_CELLS//w.shape[0])]).all():
            raise ValueError("projector must contain finite values")
    n=len(a)
    ya=_integer_array(left_target_cols,"left target columns",(n,))
    yb=_integer_array(right_target_cols,"right target columns",(n,))
    if (np.any(ya<0) or np.any(yb<0) or np.any(ya>=w.shape[1]) or np.any(yb>=w.shape[1]) or np.any(ya==yb)):
        raise ValueError("distinct valid target columns required for every pair")
    ea=_boolean_mask(left_exposed,(n,),"left_exposed",default=True)
    eb=_boolean_mask(right_exposed,(n,),"right_exposed",default=True)
    va=_boolean_mask(left_eventful,(n,),"left_eventful")
    vb=_boolean_mask(right_eventful,(n,),"right_eventful")
    if np.any(va&~ea) or np.any(vb&~eb):
        raise ValueError("event without exposure")
    rows=[]; coll=below=used=missing=silent=0
    for i,(l,r,u,v) in enumerate(zip(a,b,ya,yb)):
        row={"pair_index":i,"target_columns":[int(u),int(v)]}
        if not (ea[i] and eb[i]):
            missing+=1; row["status"]="missing"
        elif not (va[i] and vb[i]):
            silent+=1; row["status"]="observed_no_event"
        else:
            used+=1; wa=_real(w[:,int(u)],"left projector column",1); wb=_real(w[:,int(v)],"right projector column",1)
            if max(_norm(wa),_norm(wb))>cap+max(1e-12,cap*1e-8):
                raise ValueError("selected source columns exceed declared cap")
            exact=bool(np.array_equal(l,r))
            with np.errstate(over="ignore", invalid="ignore",under="ignore"):
                distance=_norm(_finite(l-r,"paired difference"))
                diff=_finite(wa-wb,"column difference")
                margins=[float(l@diff),float(-r@diff)]
                ceiling=distance*cap
            if not (math.isfinite(ceiling) and all(math.isfinite(x) for x in margins)) or (distance==0 and not exact) or (distance!=0 and ceiling==0):
                raise ValueError("paired margin or ceiling is not representable")
            coll+=int(exact); below+=int(ceiling<required)
            row.update(status="observed",exact_collision=exact,distance=distance,
                       left_margin=margins[0],right_margin=margins[1],
                       margin_upper_bound=ceiling,necessary_condition_met=ceiling>=required)
        rows.append(row)
    return {"requested_pairs":n,"observed_eventful_pairs":used,"missing_pairs":missing,
            "observed_no_event_pairs":silent,"exact_feature_collisions":coll,
            "below_required_margin_bound":below,"required_margin":required,"column_norm_cap":cap,
            "ready":used>0,"rows":rows,"left_exposure_mask_supplied":left_exposed is not None,
            "right_exposure_mask_supplied":right_exposed is not None,"diagnosis_only":True,
            "sufficiency_claimed":False,"release_permitted":False}


def stop_continue_coverage(scores, *, eos_column, labels, acceptable_content, eventful,
                           exposed=None, independently_adjudicated=False):
    """Raw full-vocabulary STOP/CONTINUE coverage with exact legal column sets.

    Rows carry an independently adjudicated STOP, CONTINUE, or UNKNOWN label.
    STOP permits only eos_column; CONTINUE permits a nonempty explicit set of
    non-EOS columns. Missing and silent rows retain requested denominators,
    never contribute a score success; UNKNOWN labels are not graded. Tied raw
    maxima are reported and not silently broken to favor the legal answer.
    No token masking, re-ranking, target leakage to inference, or fitting.
    """
    if independently_adjudicated is not True:
        raise ValueError("independently adjudicated legal STOP/CONTINUE labels required")
    s=_real(scores,"raw score matrix",2)
    n,V=s.shape
    if V<2:
        raise ValueError("at least EOS and one content column required")
    eos=_integer(eos_column,"EOS column",0,V-1)
    labels=list(labels); acceptable_content=list(acceptable_content)
    if len(labels)!=n or len(acceptable_content)!=n or any(type(x) is not str or x not in {"STOP","CONTINUE","UNKNOWN"} for x in labels):
        raise ValueError("one legal label and acceptable-content set per score row required")
    exp=_boolean_mask(exposed,(n,),"exposed",default=True)
    evt=_boolean_mask(eventful,(n,),"eventful")
    if np.any(evt&~exp):
        raise ValueError("event without exposure")
    table={k:{"requested":0,"missing":0,"observed_no_event":0,"eventful":0,"legal_wins":0,"ties":0,"eos_competition_wins":0} for k in ("STOP","CONTINUE","UNKNOWN")}
    rows=[]
    for i, (lab,allowed0) in enumerate(zip(labels, acceptable_content)):
        try:
            allowed=list(allowed0)
        except TypeError as exc:
            raise ValueError("acceptable content must be an explicit sequence") from exc
        if (any(isinstance(x,(bool,np.bool_)) or not isinstance(x,(int,np.integer)) or not 0<=x<V or x==eos for x in allowed) or len(set(allowed))!=len(allowed) or
                (lab=="CONTINUE")!=bool(allowed)):
            raise ValueError("legal content columns contradict STOP/CONTINUE/UNKNOWN label")
        allowed=[int(x) for x in allowed]
        counts=table[lab]; counts["requested"]+=1
        row={"position":i,"label":lab,"acceptable_content":allowed}
        if not exp[i]:
            counts["missing"]+=1; row["status"]="missing"
        elif not evt[i]:
            counts["observed_no_event"]+=1; row["status"]="observed_no_event"
        elif lab=="UNKNOWN":
            counts["eventful"]+=1; row["status"]="unknown_supervision"
        else:
            counts["eventful"]+=1
            legal=np.zeros(V,dtype=bool); legal[[eos] if lab=="STOP" else allowed]=True
            li=float(np.max(s[i,legal])); il=float(np.max(s[i,~legal]))
            rawmargin=li-il
            eosmargin=(li-float(s[i,eos])) if lab=="CONTINUE" else rawmargin
            if not (math.isfinite(rawmargin) and math.isfinite(eosmargin)):
                raise ValueError("raw score margin is not representable")
            top_tie=int(np.count_nonzero(s[i]==s[i].max()))>1
            # Same-legal ties remain legal-set wins; forbidden ties do not.
            counts["legal_wins"]+=int(rawmargin>0)
            counts["ties"]+=int(top_tie)
            counts["eos_competition_wins"]+=int(eosmargin>0)
            row.update(status="eventful",raw_legal_margin=rawmargin,eos_vs_content_margin=eosmargin,
                       legal_set_wins=rawmargin>0,legal_illegal_tie=rawmargin==0,max_score_tie=top_tie,
                       best_raw_score=float(s[i].max()))
        rows.append(row)
    for counts in table.values():
        counts["legal_win_fraction_requested"]=(counts["legal_wins"]/counts["requested"] if counts["requested"] else None)
        counts["legal_win_fraction_eventful"]=(counts["legal_wins"]/counts["eventful"] if counts["eventful"] else None)
    # UNKNOWN rows were intentionally not adjudicated, never report 0% as a
    # performance claim merely because counts are zero.
    table["UNKNOWN"]["legal_win_fraction_requested"]=None
    table["UNKNOWN"]["legal_win_fraction_eventful"]=None
    return {"ready_for_stop_continue_comparison":bool(table["STOP"]["eventful"] and table["CONTINUE"]["eventful"]),
            "eventful_stop_continue_coverage":table,"rows":rows,"requested_positions":n,
            "exposure_mask_supplied":exposed is not None,
            "diagnosis_only":True,"native_argmax_equivalence_claimed":False,"release_permitted":False}


def audit_delay_ring(ticks, delays, *, ring_length, exposed=None):
    """Read-only absolute-tick audit of a delayed router's exposure coverage.

    Delay orientation matches ReferenceInvariantLagPLVRouter: [src,dst].
    For each requested off-diagonal read at t, only t-delay (not a modulo
    alias) with actual source exposure qualifies. No router/ring is mutated;
    numerical activity and task correctness are not inferred from coverage.
    """
    ring=_integer(ring_length,"ring length",2,1_000_000)
    t=_integer_array(ticks,"ticks")
    d=_integer_array(delays,"delays")
    if t.ndim!=1 or any(int(v)<0 for v in t) or any(int(b)<=int(a) for a,b in zip(t[:-1],t[1:])) or d.ndim!=2 or len(d)<2 or d.shape[0]!=d.shape[1]:
        raise ValueError("ordered physical ticks and square delay matrix required")
    n=len(d); diagonal=np.eye(n,dtype=bool)
    if np.any(d[diagonal]!=0) or np.any(d[~diagonal]<=0) or np.any(d[~diagonal]>=ring):
        raise ValueError("off-diagonal delays must be positive and fit ring; diagonal must be zero")
    if len(t)*n*n>_MAX_WORK or n*n>_MAX_CELLS:
        raise ValueError("delay audit exceeds diagnostic work budget")
    exp=_boolean_mask(exposed,(len(t),n),"exposed",default=True)
    lookup={int(tick):i for i,tick in enumerate(t)}
    arrays={name:np.zeros((n,n),dtype=np.int64) for name in ("eligible_reads","destination_unexposed","history_unavailable","source_unexposed")}
    for idx,tick in enumerate(t):
        for src in range(n):
            for dst in range(n):
                if src==dst: continue
                if not exp[idx,dst]:
                    status="destination_unexposed"
                else:
                    j=lookup.get(int(tick)-int(d[src,dst]))
                    status="history_unavailable" if j is None else "source_unexposed" if not exp[j,src] else "eligible_reads"
                arrays[status][src,dst]+=1
    return {**{k:v.tolist() for k,v in arrays.items()},
            "total_off_diagonal_read_opportunities":len(t)*n*(n-1),
            "total_eligible_reads":int(arrays["eligible_reads"].sum()),"ring_length":ring,
            "ready":bool(arrays["eligible_reads"].any()),"diagnosis_only":True,
            "exposure_mask_supplied":exposed is not None,
            "assumes_full_exposure":exposed is None,
            "physical_delivery_claimed":False,"release_permitted":False}


def observational_reverberation(activity, ticks, exposed=None, **controls):
    """Reuse owner's signed observational MR diagnostic; never controls gain."""
    from ziwago.core.reverberation_diagnostics import estimate_reverberation
    raw_activity=_real(activity,"activity",1)
    t=_integer_array(ticks,"ticks",raw_activity.shape)
    if np.any(raw_activity<0) or any(int(v)<0 for v in t) or any(int(b)<=int(a) for a,b in zip(t[:-1],t[1:])):
        raise ValueError("nonnegative activity and ordered nonnegative physical ticks required")
    e=None if exposed is None else _boolean_mask(exposed,t.shape,"exposed")
    report=asdict(estimate_reverberation(raw_activity,t,e,**controls))
    report.update(diagnosis_only=True,causal_branching_claimed=False,release_permitted=False)
    return report
