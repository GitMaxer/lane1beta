"""Wave 36: clipped affine trace clock and strict held-epoch geometry.
Analytic result is for observation only. The exact native shadow runs the
original FP32 multiply, add, clamp on each physical trace tick.
"""
from dataclasses import dataclass
import math
import numpy as np

DECAY = .85
CAP = 8.
MAX_EPOCH = 512


def _array(x,name,limit):
    a=np.asarray(x)
    if a.dtype.kind not in "iuf" or a.size==0:
        raise ValueError(f"{name}: numeric nonempty tensor")
    a=np.array(a,dtype=np.float64,copy=True)
    if not np.isfinite(a).all() or np.any(a<0) or np.any(a>limit):
        raise ValueError(f"{name}: range")
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class Epoch:
    """Complete explicit contiguous schedule for disposable shadow replay.
    Half-open physical ticks; no inference that a live owner will hold them.
    """
    start: int
    end: int

    def __post_init__(self):
        if (type(self.start) is not int or type(self.end) is not int
                or not 0<=self.start<self.end<=2**53-1
                or self.end-self.start>MAX_EPOCH):
            raise ValueError("epoch clock")

    @property
    def ticks(self):
        return self.end-self.start


def validate_schedule(epochs, next_tick):
    epochs=tuple(epochs)
    if (not epochs or len(epochs)>128 or type(next_tick) is not int
            or any(not isinstance(e,Epoch) for e in epochs)
            or epochs[0].start!=next_tick
            or any(a.end!=b.start for a,b in zip(epochs,epochs[1:]))):
        raise ValueError("complete contiguous replay required")
    return epochs


class TraceSegment:
    """Constant drive u, e_{k+1}=clip(.85 e_k+u,0,8).

    For fixed nonnegative u and e_0 in [0,8], clipping the unclipped
    geometric solution is exact in real arithmetic: once the upper
    bound is reached, the fixed point is at or above the bound.
    FP32 bounds assume separately rounded multiply and add, finite values
    and round-to-nearest. No native bitwise equivalence from this formula.
    """
    def __init__(self,initial,drive,steps):
        if type(steps) is not int or not 0<=steps<=MAX_EPOCH:
            raise ValueError("trace horizon")
        self.initial=_array(initial,"trace",CAP)
        self.drive=_array(drive,"constant drive",CAP)
        if self.initial.shape!=self.drive.shape:
            raise ValueError("trace geometry")
        self.steps=steps

    def _coeff(self,k):
        if type(k) is not int or not 0<=k<=self.steps:
            raise ValueError("trace query outside epoch")
        a=DECAY**k
        g=-math.expm1(k*math.log(DECAY))/(1-DECAY)
        return a,g

    def at(self,k):
        a,g=self._coeff(k)
        return np.clip(a*self.initial+g*self.drive,0,CAP)

    def fp32_bound(self,k):
        _,g=self._coeff(k)
        # One absolute disturbance bound covers coefficient conversion,
        # rounding multiply/add and subnormals. Clip is 1-Lipschitz.
        eta=4*2.**-24*(CAP+self.drive+1)+1e-35
        return eta*g+1e-12


def fixed_activity(previous,current):
    """Exact numerical equality, not approximate convergence.
    Reject invalid state; caller must own deterministic held inputs/maps.
    """
    a=np.asarray(previous); b=np.asarray(current)
    if (a.dtype!=np.float32 or b.dtype!=np.float32 or a.shape!=b.shape
            or a.size==0 or not np.isfinite(a).all() or not np.isfinite(b).all()
            or np.any(a<0) or np.any(a>2) or np.any(b<0) or np.any(b>2)):
        raise ValueError("FP32 activity contract")
    # Include signed zero, even though it is irrelevant to source selection.
    return bool(np.array_equal(a.view(np.uint32),b.view(np.uint32)))
