"""Finite precision qualification of a scalar exponential idle law.

For normal FP32 values and fixed positive coefficient, bound relative
rounding error of N consecutive multiplications versus FP64 ideal. This
is a component bound, not whole-owner byte parity, physiological tick
skipping or an equivalence claim for nonlinear resource/HetSyn rules.
"""
import math
import torch

def exponential_bound(initial,steps,tau):
    if (not isinstance(initial,torch.Tensor) or initial.dtype!=torch.float32 or initial.device.type!="cpu"
            or not torch.isfinite(initial).all() or type(steps) is not int or not 1<=steps<=10000
            or type(tau) not in (int,float) or not math.isfinite(tau) or tau<=0):
        raise ValueError("finite bounded FP32 exponential inputs required")
    alpha=math.exp(-1./tau)
    a32=float(torch.tensor(alpha,dtype=torch.float32))
    if a32<=0:raise ValueError("rounded coefficient underflow")
    ideal=initial.double()*math.exp(-steps/tau)
    # Only normal nonzero endpoints admitted. Monotone scalar decay
    # ensures all intermediate exact magnitudes are >= final ideal.
    admitted=(initial==0)|((ideal.abs()>=torch.finfo(torch.float32).tiny*2)&(initial.abs()>=torch.finfo(torch.float32).tiny*2))
    if not bool(admitted.all()):raise ValueError("subnormal path outside relative bound")
    u=2.**-24
    coeff_error=abs(a32/alpha-1.)
    relative=math.expm1(steps*(math.log1p(coeff_error)+math.log1p(u)))
    # FP64 reference evaluation roundoff safely covered by tiny allowance.
    return ideal,ideal.abs()*relative+ideal.abs()*1e-14


def measure_bound(initial,actual,steps,tau):
    if actual.shape!=initial.shape or actual.dtype!=torch.float32 or not torch.isfinite(actual).all():
        raise ValueError("invalid observed scalar reservoir")
    ideal,limit=exponential_bound(initial,steps,tau)
    error=(actual.double()-ideal).abs()
    return dict(max_abs_error=float(error.max()),max_abs_bound=float(limit.max()),
                within=bool((error<=limit).all()))
