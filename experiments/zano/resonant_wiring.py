"""Wave 32: held-out innovation lag + phase-consistency gate (research shadow).

No topology, clock, in-flight event, checkpoint or native state writes.
A predictive association conditional on *observed* covariates is not a
causal discovery proof: hidden common causes can still pass the gate.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class LagScore:
    delay: int
    coefficient: float
    train_gain: float
    validation_gain: float


@dataclass(frozen=True)
class LagReceipt:
    proposed_delay: int | None
    accepted: bool
    reason: str
    train_rows: int
    validation_rows: int
    train_gain: float
    validation_gain: float
    train_margin: float
    validation_margin: float
    phase_train_strength: float | None
    phase_validation_alignment: float | None
    scores: tuple[LagScore, ...]


def _array(data, name):
    v = np.asarray(data)
    if v.dtype.kind not in "iuf":
        raise ValueError(f"{name}: require real numeric data")
    v = v.astype(np.float64, copy=False)
    if not np.isfinite(v).all() or np.any(np.abs(v)>1e6):
        raise ValueError(f"{name}: nonfinite or outside numeric admission")
    return v


def _residual(values, nuisance, split):
    """Fit on t=1..split-1 only; apply the frozen AR(1)+nuisance model."""
    idx = np.arange(1,len(values))
    design = np.column_stack((values[idx-1], nuisance[idx], nuisance[idx-1]))
    train = idx < split
    means = design[train].mean(axis=0)
    scales = design[train].std(axis=0)
    scales[scales < 1e-12] = 1.
    design = np.column_stack((np.ones(len(idx)),(design-means)/scales))
    # SVD least squares (including rank-deficient nuisance); no held-out fit.
    coef = np.linalg.lstsq(design[train],values[idx[train]],rcond=1e-10)[0]
    residual = np.zeros(len(values))
    residual[idx] = values[idx]-design@coef
    return residual


def _gain(target, source, beta):
    total = float(target@target)
    if total <= 1e-12:
        return 0.
    err = target-beta*source
    return 1-float(err@err)/total


def estimate_lag(source, target, *, nuisance=None, source_phase=None,
                 target_phase=None, delays=tuple(range(10,51)),
                 train_fraction=.6, min_gain=.05, min_margin=.025,
                 min_rows=128):
    """Select on chronological train only, reject on later disjoint validation.

    All lag candidates use identical target rows. Residuals are obtained with
    separate frozen source/target AR(1)+observed-nuisance fits. Nuisance must
    be available no later than its own timestamp; caller owns provenance.
    Validation checks the selected lag and its margin vs *all* other frozen
    candidates; it never chooses a replacement. A gap of max_delay+1 makes
    validation source/target histories disjoint from training observations.
    """
    s,t = _array(source,"source"),_array(target,"target")
    if s.ndim!=1 or t.shape!=s.shape:
        raise ValueError("paired 1D history")
    if nuisance is None:
        c=np.empty((len(s),0),dtype=np.float64)
    else:
        c=_array(nuisance,"nuisance")
        if c.ndim==1: c=c[:,None]
        if c.ndim!=2 or c.shape[0]!=len(s) or c.shape[1]>32:
            raise ValueError("nuisance geometry")
    ds=tuple(delays)
    if len(ds)<2 or any(type(d) is not int or not 1<=d<=64 for d in ds) or len(set(ds))!=len(ds):
        raise ValueError("candidate delays")
    ds=tuple(sorted(ds))
    if (type(min_rows) is not int or min_rows<32
            or not math.isfinite(train_fraction) or not .4<=train_fraction<=.8
            or not math.isfinite(min_gain) or not 0<min_gain<=1
            or not math.isfinite(min_margin) or not 0<min_margin<=1):
        raise ValueError("estimator configuration")
    if (source_phase is None)!=(target_phase is None):
        raise ValueError("both phase histories required")
    if source_phase is not None:
        p,q=_array(source_phase,"source_phase"),_array(target_phase,"target_phase")
        if p.shape!=s.shape or q.shape!=s.shape:
            raise ValueError("phase geometry")
    split=int(len(s)*train_fraction)
    train=np.arange(max(ds)+1,split)
    valid=np.arange(split+max(ds)+1,len(s))
    def empty(reason):
        return LagReceipt(None,False,reason,len(train),len(valid),0.,0.,0.,0.,None,None,())
    if min(len(train),len(valid))<max(min_rows,8*(2*c.shape[1]+2)):
        return empty("insufficient_history")
    sr,tr=_residual(s,c,split),_residual(t,c,split)
    # Reject nearly deterministic/constant innovation channels instead of
    # reporting a huge fractional score on roundoff.
    def informative(r, original, ix):
        return float(np.mean(r[ix]**2))>max(1e-12,1e-8*float(np.var(original[:split])))
    if not informative(sr,s,np.arange(1,split)) or not informative(tr,t,train) or not informative(tr,t,valid):
        return empty("insufficient_innovation")
    scores=[]
    for d in ds:
        x,y=sr[train-d],tr[train]
        norm=float(x@x)
        beta=float(x@y)/norm if norm>1e-12 else 0.
        scores.append(LagScore(d,beta,_gain(y,x,beta),_gain(tr[valid],sr[valid-d],beta)))
    ranked=sorted(scores,key=lambda a:(-a.train_gain,a.delay))
    top=ranked[0]
    tm=top.train_gain-ranked[1].train_gain
    vm=top.validation_gain-max(a.validation_gain for a in ranked[1:])
    if top.train_gain<min_gain: reason="weak_train_prediction"
    elif tm<min_margin: reason="ambiguous_train_delay"
    elif top.validation_gain<min_gain: reason="weak_validation_prediction"
    elif vm<min_margin: reason="ambiguous_validation_delay"
    else: reason="accepted"
    strength=alignment=None
    if source_phase is not None:
        # Learn phase offset on train only, verify alignment on held-out.
        # Constant common additive phase offset cancels; time-varying
        # channel-dependent mixing does not.
        z=np.exp(1j*(q[train]-p[train-top.delay])).mean()
        strength=float(abs(z))
        alignment=float(np.real(np.exp(1j*(q[valid]-p[valid-top.delay])).mean()*np.conj(z)/strength)) if strength>1e-12 else 0.
        strength=max(0.,min(1.,strength))
        alignment=max(-1.,min(1.,alignment))
    return LagReceipt(top.delay,reason=="accepted",reason,len(train),len(valid),
                      top.train_gain,top.validation_gain,tm,vm,strength,alignment,tuple(scores))


def propose_delay(current, receipt, *, enabled=False, minimum=1, maximum=64):
    """One integer step per independently approved window. No event retiming."""
    if (type(current) is not int or type(minimum) is not int or type(maximum) is not int
            or not 1<=minimum<=current<=maximum<=64 or type(enabled) is not bool):
        raise ValueError("physical delay bounds")
    if not enabled or not receipt.accepted:
        return current
    d=receipt.proposed_delay
    if type(d) is not int or not minimum<=d<=maximum:
        raise ValueError("proposal outside physical delay bounds")
    return current+(d>current)-(d<current)


def resonant_gain(receipt, *, enabled=False, ceiling=1.2, min_alignment=.6):
    """Phase bonus cannot create a path or promote ambiguous rate evidence."""
    if (type(enabled) is not bool or not math.isfinite(ceiling) or not 1<=ceiling<=1.5
            or not math.isfinite(min_alignment) or not 0<=min_alignment<1):
        raise ValueError("resonance configuration")
    a,b=receipt.phase_train_strength,receipt.phase_validation_alignment
    if not enabled or not receipt.accepted or a is None or b is None or min(a,b)<min_alignment:
        return 1.
    return 1+(ceiling-1)*(min(a,b)-min_alignment)/(1-min_alignment)
