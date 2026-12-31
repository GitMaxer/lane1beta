"""Explicit gain alternative under next-step certified support; never silent rewrite."""
from dataclasses import dataclass
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import vector
from ..y266.gain import GainPlan,gain

def quadratic_interval(a,b,c,lo=0.,hi=1.):
    """Subset of [lo,hi] satisfying a t²+b t+c<=0 for convex a>=0."""
    if not np.isfinite([a,b,c,lo,hi]).all() or a< -1e-12 or lo>hi:raise ValueError('convex bounded inequality')
    a=max(0.,a)
    if a<=1e-15:
        if abs(b)<=1e-15:return (lo,hi) if c<=0 else None
        root=-c/b
        if b>0:hi=min(hi,root)
        else:lo=max(lo,root)
    else:
        disc=b*b-4*a*c
        if disc<0:return None
        # Avoid cancellation in the small root.
        h=-.5*(b+np.copysign(np.sqrt(max(0.,disc)),b))
        if h==0:r1=r2=-b/(2*a)
        else:r1,r2=h/a,c/h
        lo=max(lo,min(r1,r2));hi=min(hi,max(r1,r2))
    return (lo,hi) if lo<=hi else None

@dataclass(frozen=True)
class Choice:
    status:str
    requested:float
    chosen:float|None
    vector:np.ndarray|None
    distance:float|None
    execution_permitted:bool=False

def _satisfies(p,q,g):
    _,y=p.read(q,g);return y is not None

def _feasible(q,p,g,next_plan,next_gain,budget):
    u=p.owner.theta.basis;z=q@u
    if next_plan is not None:
        b=next_plan.bracket(next_gain)
        if b is None:return []
        i,j,_=b;nc=tuple(next_plan.certs[k] for k in sorted({i,j}));v=next_plan.owner.theta.basis
    else:nc=();v=None
    def support(c):return np.linalg.norm(q)<=c.max_norm and float((z@c.inv_gram)@z)<=c.max_leverage
    start=max(0.,g-budget);end=min(1.,g+budget);ranges=[]
    # Valid isolated knots can survive when one adjacent anchor is unsupported.
    for i,(t,k) in enumerate(p.knots):
        if start<=t<=end and support(p.certs[i]):ranges.append((t,t))
    for i,((g0,_),(g1,_)) in enumerate(zip(p.knots,p.knots[1:])):
        if not support(p.certs[i]) or not support(p.certs[i+1]):continue
        L=max(0.,(start-g0)/(g1-g0));H=min(1.,(end-g0)/(g1-g0))
        if L>H:continue
        y0=q+(z@p.certs[i].matrix)@u.T;d=(z@(p.certs[i+1].matrix-p.certs[i].matrix))@u.T
        for c in nc:
            # Small conservative padding; actual stock gate is independently rechecked.
            r=quadratic_interval(float(d@d),float(2*y0@d),float(y0@y0-c.max_norm**2)+1e-12,L,H)
            if r is None:break
            L,H=r;a=y0@v;h=d@v;P=c.inv_gram
            r=quadratic_interval(float(h@P@h),float(2*a@P@h),float(a@P@a-c.max_leverage)+1e-12,L,H)
            if r is None:break
            L,H=r
        else:ranges.append((g0+(g1-g0)*L,g0+(g1-g0)*H))
    return ranges

def choose(plan,x,requested,*,next_plan=None,next_gain=None,max_deviation=.15):
    if type(plan) is not GainPlan or type(max_deviation) not in (int,float) or not np.isfinite(max_deviation) or not 0<=max_deviation<=.25:
        raise ValueError('explicit bounded gain alternative')
    g=gain(requested)
    def deny(s):return Choice(s,g,None,None,None)
    if not plan.current() or not plan.qualified:return deny('unqualified_or_stale')
    q=vector(x,plan.owner.theta.width)
    if next_plan is not None:
        if type(next_plan) is not GainPlan or next_plan.owner is not plan.owner or next_gain is None:raise ValueError('same owner and next requested gain')
        next_gain=gain(next_gain)
        if not next_plan.current() or not next_plan.qualified:return deny('next_unqualified_or_stale')
    elif next_gain is not None:raise ValueError('next plan required')
    def actual(t):
        _,out=plan.read(q,t)
        if out is None or (next_plan is not None and not _satisfies(next_plan,out,next_gain)):return None
        return out
    out=actual(g)
    if out is not None:return Choice('requested_supported',g,g,out,0.)
    ranges=_feasible(q,plan,g,next_plan,next_gain,float(max_deviation));candidates=[]
    for a,b in ranges:
        # Project onto each interval. Numerical boundary points have an inside fallback.
        x=min(max(g,a),b)
        candidates.extend((x,(x+(a+b)*.5)*.5))
    for t in sorted({max(0.,min(1.,float(v))) for v in candidates},key=lambda t:(abs(t-g),t)):
        if abs(t-g)>max_deviation+1e-12:continue
        out=actual(t)
        if out is not None:
            if not plan.current() or (next_plan is not None and not next_plan.current()):return deny('stale')
            return Choice('explicit_gain_alternative',g,t,out,abs(t-g))
    return deny('no_supported_gain_alternative')
