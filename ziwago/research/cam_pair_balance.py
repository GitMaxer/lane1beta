"""Small training-only paired midpoint geometry for native projector credit.

A live observed feature plus the stored, genuinely observed opposite training
feature define a mixed-time pair. Preserve frozen and mixed contrast directions
in Q's complement; never install a bias or an inference-time classifier.
"""
from __future__ import annotations
import math
import torch


def _project(x,Q,R):
    p=x-Q@(Q.T@x) if Q.shape[1] else x
    # R built in Q complement; reproject for numerical guard.
    if R.shape[1]:p=p-R@(R.T@p)
    return p-Q@(Q.T@p) if Q.shape[1] else p


def balance_directions(mid,reference_diff,live_diff,Q):
    """Bounded midpoint correction and same-norm rotated null control.

    Both directions are orthogonal to the projected reference and mixed
    contrasts and to Q. The control is also orthogonal to the midpoint.
    Preserve the magnitude of available midpoint innovation; do not normalize
    arbitrarily small innovations to a unit vector.
    """
    if (mid.ndim!=1 or reference_diff.shape!=mid.shape or live_diff.shape!=mid.shape
        or Q.ndim!=2 or Q.shape[0]!=len(mid) or Q.dtype!=torch.float64
        or not all(isinstance(t,torch.Tensor) and t.dtype==torch.float64 and t.device.type=='cpu' and bool(torch.isfinite(t).all()) for t in (mid,reference_diff,live_diff,Q))):
        raise ValueError('Require finite native mixed pair and protected coordinates')
    if Q.shape[1] and not torch.allclose(Q.T@Q,torch.eye(Q.shape[1],dtype=Q.dtype),atol=1e-9,rtol=0):
        raise ValueError('Nonorthogonal protection basis')
    empty=Q[:,:0]
    M=torch.stack([_project(d,Q,empty) for d in (reference_diff,live_diff)],dim=1)
    U,sv,_=torch.linalg.svd(M,full_matrices=False)
    rank=int((sv>1e-10*max(1.,float(sv.max()))).sum()) if len(sv) else 0
    R=U[:,:rank]
    if rank and Q.shape[1] and float((Q.T@R).norm())>1e-8:raise ValueError('Mixed contrast subspace not in protected complement')
    a=_project(mid,Q,R)/max(1.,float(mid.norm()))
    n=float(a.norm())
    # If direction is effectively zero, neither active nor matched control applies.
    if n<=1e-10:return torch.zeros_like(a),torch.zeros_like(a),rank
    unit=a/n
    for shift in range(1,len(a)):
        v=_project(a.roll(shift),Q,R)
        v=v-unit*torch.dot(v,unit);m=float(v.norm())
        if m>1e-10:
            b=v*(n/m)
            # Guard actual FP64 geometry, not an assertion about later
            # source-dtype rounded total update or changing neural features.
            for u in (a,b):
                if (abs(float(reference_diff@u))>1e-8*max(1.,float(reference_diff.norm()))
                    or abs(float(live_diff@u))>1e-8*max(1.,float(live_diff.norm()))
                    or Q.shape[1] and float((Q.T@u).norm())>1e-8):
                    raise RuntimeError('Pair balance geometry violated protected contrast')
            if abs(float(mid@b))>1e-8*max(1.,float(mid.norm())) or float(mid@a)<-1e-12:
                raise RuntimeError('Midpoint control is not null or active lever is negative')
            return a,b,rank
    return torch.zeros_like(a),torch.zeros_like(a),rank


def midpoint_request(read,partner,reference_diff,w,Q,*,sign,gain,strength,temperature,rotated=False):
    """One bounded directional request to subtract paired center offset.

    Actual pair coordinates are mixed-time: live observed read, cached
    opposite *observed* training read. Weights are the real pre-update W.
    The scalar gate is the same rule for active and null; neither uses
    reserve information. Returned request is for EOS column, opposite for
    canonical continuation column; no mutation or bias.
    """
    if (type(sign) is not int or sign not in (-1,1) or type(rotated) is not bool
        or any(type(v) not in (int,float) or not math.isfinite(v) for v in (gain,strength,temperature))
        or gain<=0 or not 0<=strength<=1 or not .1<=temperature<=2
        or w.shape!=read.shape or partner.shape!=read.shape or not bool(torch.isfinite(w).all())):
        raise ValueError('Invalid native midpoint request')
    mid=(read+partner)*.5;live_diff=sign*(read-partner)
    a,b,rank=balance_directions(mid,reference_diff,live_diff,Q)
    h=float(mid@w);s=float(live_diff@w);lever=float(mid@a)
    slope=math.tanh(h/temperature)
    amp=gain*strength*abs(slope)*min(1.,float(read.norm()))
    # With one balanced rank-two column update, delta_w=2*amp*a.
    # Do not request a step that by itself crosses h=0.
    if lever<=1e-12:amp=0.
    else:amp=min(amp,abs(h)/(2*lever))
    u=b if rotated else a
    request=-math.copysign(amp,h)*u if h!=0. else torch.zeros_like(u)
    return request,dict(mixed_h_before=h,mixed_s_before=s,mixed_min_pair_margin_before=s*.5-abs(h),
        reference_s_before=float(reference_diff@w),midpoint_norm=float(mid.norm()),
        midpoint_lever=lever,active_direction_norm=float(a.norm()),control_direction_norm=float(b.norm()),
        projected_contrast_rank=rank,midpoint_slope=slope,amplitude=amp,rotated_control=rotated,
        direction_dot_midpoint=float(mid@u),direction_dot_reference_diff=float(reference_diff@u),
        direction_dot_live_diff=float(live_diff@u),direction_protected_norm=float((Q.T@u).norm()) if Q.shape[1] else 0.,
        auxiliary_norm=math.sqrt(2.)*float(request.norm()),
        requested_delta_h=2*float(mid@request),requested_delta_reference_s=2*float(reference_diff@request),
        requested_delta_mixed_s=2*float(live_diff@request)),mid,live_diff
