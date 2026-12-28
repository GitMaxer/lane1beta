"""Detached finite-state temporal credit encoding of observed native increments.

This is not a native plasticity law. Inputs are signed increments observed
at the physical eligibility writer; no reward, target, weights or future
observations are required for online encoding. The optional target-age
linear readout is fitted on independently labelled calibration schedules.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch


class CreditTraceBank:
    """Bounded floating-point states, exact continuous linear transition.

    Cascade A = (-I + shift)/tau, state receives an impulse only in channel
    zero. Parallel exponentials receive it in every channel. Both banks
    have exactly the same number of FP64 state values; native comparison
    retains its original single FP32 trace, not an equal-byte baseline.
    """
    def __init__(self, contact_shape, *, mode, taus, channels=5):
        if (type(contact_shape) is not tuple or not contact_shape
                or any(type(n) is not int or n<1 for n in contact_shape)
                or math.prod(contact_shape)>4096 or type(channels) is not int
                or not 1<=channels<=8 or mode not in ("cascade","parallel")
                or type(taus) is not tuple or len(taus)!=(1 if mode=="cascade" else channels)
                or any(type(t) not in (int,float) or not math.isfinite(t) or not 1<=t<=10000 for t in taus)):
            raise ValueError("invalid bounded credit trace geometry")
        self.mode=mode;self.taus=taus;self.channels=channels
        self.state=torch.zeros((channels,*contact_shape),dtype=torch.float64)
        self.tick=0

    @torch.no_grad()
    def update(self, tick, increment=None):
        """Advance to a strictly later tick and optionally add one impulse."""
        if type(tick) is not int or not self.tick<tick<=100000:
            raise ValueError("positive monotonic local tick required")
        if increment is not None and (not isinstance(increment,torch.Tensor)
                or increment.shape!=self.state.shape[1:]
                or increment.device.type!="cpu" or not increment.is_floating_point()
                or not bool(torch.isfinite(increment).all())):
            raise ValueError("finite measured contact increment required")
        dt=tick-self.tick
        if self.mode=="parallel":
            advance=torch.tensor([math.exp(-dt/tau) for tau in self.taus],dtype=torch.float64)
            new=self.state*advance.reshape((-1,)+(1,)*(self.state.ndim-1))
            if increment is not None:new=new+increment.double().unsqueeze(0)
        else:
            x=dt/self.taus[0]
            # exp(-x)*x**k/k! in the log domain for large x.
            coeff=[math.exp(-x+k*math.log(x)-math.lgamma(k+1)) for k in range(self.channels)]
            new=torch.zeros_like(self.state)
            for i in range(self.channels):
                for j in range(i+1):
                    new[i].add_(self.state[j],alpha=coeff[i-j])
            if increment is not None:new[0]+=increment.double()
        if not bool(torch.isfinite(new).all()):
            raise ValueError("credit trace transition overflow")
        self.state=new;self.tick=tick

    @property
    def state_bytes(self):
        return self.state.numel()*self.state.element_size()


@dataclass(frozen=True)
class AgeReadout:
    ages: tuple
    coeffs: torch.Tensor
    channels: int
    ridge: float

    def predict(self, state, *, age):
        if (type(age) is not int or age not in self.ages or not isinstance(state,torch.Tensor)
                or state.ndim<2 or state.shape[0]!=self.channels
                or state.dtype!=torch.float64 or state.device.type!="cpu"
                or not torch.isfinite(state).all()):
            raise ValueError("invalid age readout input or uncalibrated age")
        if self.coeffs.shape!=(len(self.ages),self.channels) or not torch.isfinite(self.coeffs).all():
            raise ValueError("invalid readout coefficients")
        return torch.einsum("i,i...->...",self.coeffs[self.ages.index(age)],state)


def fit_age_readout(examples, *, ridge=.01, relative_weighting=False):
    """Fit shared coefficients per declared age on explicit training data.

    Each example is (age, state[K,...], measured original increment[...]).
    Ridge strength is relative to mean Gram diagonal. No held-out event data
    should be passed here; seed/family disjointness is enforced by probe.
    """
    if (type(ridge) not in (int,float) or not math.isfinite(ridge)
            or ridge<=0 or type(relative_weighting) is not bool or type(examples) not in (tuple,list) or not examples):
        raise ValueError("positive finite training regularizer and examples required")
    grouped={};k=None
    for age,state,target in examples:
        if (type(age) is not int or age<0 or not isinstance(state,torch.Tensor)
                or not isinstance(target,torch.Tensor) or state.ndim<2
                or state.shape[1:]!=target.shape or not 1<=state.shape[0]<=8
                or state.dtype!=torch.float64 or target.dtype!=torch.float64
                or state.device.type!="cpu" or target.device.type!="cpu"
                or not torch.isfinite(state).all() or not torch.isfinite(target).all()):
            raise ValueError("invalid measured training example")
        if k is None:k=state.shape[0]
        if state.shape[0]!=k:raise ValueError("mixed trace bank geometry")
        scale=1.
        if relative_weighting:
            norm=float(target.norm())
            if not math.isfinite(norm) or norm<=1e-12:
                raise ValueError("relative calibration requires nonzero measured target")
            scale=1./norm
        grouped.setdefault(age,[]).append((state.reshape(k,-1).T*scale,target.flatten()*scale))
    ages=tuple(sorted(grouped));weights=[]
    for age in ages:
        z=torch.cat([v[0] for v in grouped[age]]);y=torch.cat([v[1] for v in grouped[age]])
        gram=z.T@z;scale=float(gram.diag().mean())
        if not math.isfinite(scale) or scale<=0:raise ValueError("no finite training exposure")
        w=torch.linalg.solve(gram+ridge*scale*torch.eye(k,dtype=z.dtype),z.T@y)
        if not torch.isfinite(w).all():raise ValueError("nonfinite calibrated readout")
        weights.append(w)
    return AgeReadout(ages,torch.stack(weights),k,float(ridge))
