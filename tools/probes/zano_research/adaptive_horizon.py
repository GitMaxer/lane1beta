"""Wave 35: conditional value-only horizon certificate for held native Mesh.

Real-arithmetic map F(x)=clip(max(z, A x),0,2), A=r(.85 I+.15 W^T).
A nonnegative, row-normalized source contact map gives ||A||_1<1.
Optional FP32 disturbance envelope is a declared arithmetic model, NOT
a proven platform-independent native/CUDA guarantee. No physical skip,
clock advance, source/eligibility substitution, training or readout hook.
"""
from dataclasses import dataclass
import math
import numpy as np


def _real(data,name):
    a=np.asarray(data)
    if a.dtype.kind not in "iuf":
        raise ValueError(f"{name}: real numeric data")
    a=np.array(a,dtype=np.float64,copy=True)
    if not np.isfinite(a).all():
        raise ValueError(f"{name}: finite data")
    return a


@dataclass(frozen=True)
class HeldWindow:
    start_tick: int
    end_tick: int
    held_until: int
    next_event_tick: int | None
    schedule_complete: bool=False
    topology_held: bool=False
    chemistry_held: bool=False
    consumer: str="physical"

    def __post_init__(self):
        if (any(type(v) is not int for v in (self.start_tick,self.end_tick,self.held_until))
                or not 0<=self.start_tick<self.end_tick<=2**53-1
                or self.end_tick-self.start_tick>256
                or not self.start_tick<=self.held_until<=2**53-1
                or (self.next_event_tick is not None and
                    (type(self.next_event_tick) is not int or not self.start_tick<self.next_event_tick<=2**53-1))
                or any(type(v) is not bool for v in (self.schedule_complete,self.topology_held,self.chemistry_held))
                or self.consumer not in ("physical","source","eligibility","optional_value_only")):
            raise ValueError("held window contract")


@dataclass(frozen=True)
class HorizonReceipt:
    allow: bool
    reason: str
    tick: int
    remaining: int
    mean_l1_bound: float | None
    linf_bound: float | None
    residual_mean_l1: float | None


class HeldMesh:
    """Copied fixed sparse operator; duplicate slots summed by destination."""
    def __init__(self,targets,weights,zonal,retention,*,arithmetic="real"):
        t=np.asarray(targets)
        w,z=_real(weights,"weights"),_real(zonal,"zonal")
        if (t.dtype.kind not in "iu" or t.ndim!=2 or min(t.shape)<1
                or t.shape!=w.shape or z.shape!=(len(t),)
                or np.any(t<0) or np.any(t>=len(t)) or np.any(w<0) or np.any(w>1)
                or np.any(z<0) or np.any(z>2)
                or not math.isfinite(retention) or not .35<=retention<=.92
                or arithmetic not in ("real","fp32_assumed")):
            raise ValueError("held operator admission")
        self.n=len(t); self.r=float(retention)
        totals=np.array([math.fsum(row) for row in w])
        if np.any((totals!=0)&(np.abs(totals-1)>1e-6)):
            raise ValueError("normalized active rows required")
        self.targets=np.array(t,dtype=np.int64,copy=True)
        self.weights=w; self.zonal=z
        self.q=self.r*(.85+.15*float(max(totals)))
        if not self.q<1: raise ValueError("noncontractive operator")
        col=np.bincount(self.targets.ravel(),weights=w.ravel(),minlength=self.n)
        self.qinf=self.r*(.85+.15*float(max(col)))
        cj=np.full(self.n,self.r*.85)
        # One coefficient per (source,destination), including self identity.
        for i,(tr,wr) in enumerate(zip(self.targets,w)):
            co={}
            for j,a in zip(tr,wr):
                co[int(j)]=co.get(int(j),0.)+float(a)
            for j,a in co.items():
                cj[j]=max(cj[j],self.r*(.15*a+(.85 if j==i else 0.)))
        self.max_coeff=cj
        if arithmetic=="fp32_assumed":
            # Conservative model for finite nonnegative FP32 mul/scatter/add,
            # including scalar rounding and subnormal allowance. Treat the
            # fixed z as the exact observed clipped FP32 zonal proposal.
            # Actual platform conformance must be checked independently.
            fan=np.bincount(self.targets.ravel(),minlength=self.n)
            u=2.**-24
            k=fan+16
            if np.any(k*u>=.01): raise ValueError("roundoff model fan-in")
            gamma=k*u/(1-k*u)
            self.eta=4*gamma*np.maximum(1.,2*self.r*(.85+.15*col))+1e-35
        else:
            self.eta=np.zeros(self.n)
        self.arithmetic=arithmetic
        for a in (self.targets,self.weights,self.zonal,self.max_coeff,self.eta):
            a.setflags(write=False)

    def state(self,x):
        a=_real(x,"population")
        if a.shape!=(self.n,) or np.any(a<0) or np.any(a>2):
            raise ValueError("population geometry/range")
        return a

    def step(self,x):
        x=self.state(x)
        field=np.bincount(self.targets.ravel(),weights=(x[:,None]*self.weights).ravel(),minlength=self.n)
        return np.clip(np.maximum(self.zonal,self.r*(.85*x+.15*field)),0,2)

    @staticmethod
    def series(q,h):
        # q in [0,1), bounded horizon, stable even near one.
        return math.fsum(q**i for i in range(h))

    def envelope(self,x,h):
        """Bounds all future prefixes 1..h, not only the endpoint.

        s=|F(x)-x|+eta. For any future state y under the declared error
        envelope, |y_next-x| <= A|y-x|+s. Hence total L1 <=
        sum(s) * sum(q^i). The per-destination maximum coefficient gives
        a second bound, tightened by the infinity-norm contraction if
        available. The arithmetic model is a prerequisite, not inferred.
        """
        if type(h) is not int or not 0<=h<=256:
            raise ValueError("horizon")
        x=self.state(x); residual=np.abs(self.step(x)-x)
        if h==0: return 0.,0.,float(np.mean(residual))
        s=residual+self.eta
        mass=math.fsum(s)
        total=mass*self.series(self.q,h)
        local=s+self.max_coeff*(mass*self.series(self.q,h-1))
        peak=min(total,float(max(local)))
        if self.qinf<1:
            peak=min(peak,float(max(s))*self.series(self.qinf,h))
        # Conservative small numerical slack for this FP64 implementation.
        return min(2.,total/self.n+1e-12),min(2.,peak+1e-12),float(np.mean(residual))

    def advise(self,x,tick,window,*,enabled=False,mean_tol=.001,peak_tol=.005):
        if (not isinstance(window,HeldWindow) or type(tick) is not int
                or not window.start_tick<tick<=window.end_tick
                or type(enabled) is not bool or not math.isfinite(mean_tol)
                or not math.isfinite(peak_tol) or not 0<mean_tol<=2 or not 0<peak_tol<=2):
            raise ValueError("advisor configuration")
        x=self.state(x); h=window.end_tick-tick
        def veto(reason): return HorizonReceipt(False,reason,tick,h,None,None,None)
        if not enabled: return veto("disabled")
        if window.consumer!="optional_value_only": return veto("physical_or_source_consumer")
        if not window.schedule_complete: return veto("unknown_event_schedule")
        if not window.topology_held or not window.chemistry_held: return veto("unsealed_owner")
        if window.held_until<window.end_tick: return veto("input_boundary")
        if window.next_event_tick is not None and window.next_event_tick<=window.end_tick:
            return veto("scheduled_event")
        if not h: return veto("horizon_reached")
        mean,peak,res=self.envelope(x,h)
        allow=mean<=mean_tol and peak<=peak_tol
        return HorizonReceipt(allow,"certified_optional_value" if allow else "residual_bound",
                              tick,h,mean,peak,res)
