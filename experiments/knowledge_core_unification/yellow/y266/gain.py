"""Source-qualified continuous gain interpolation on actual discrete residual M.
No extrapolation, no physiological authority or live hook.
"""
from dataclasses import dataclass,field
import bisect
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import (
    Memory,Pair,canonical,freeze,name,hashparts,vector)

def gain(x):
    if type(x) not in (int,float) or not np.isfinite(x) or not 0<=x<=1:raise ValueError('bounded measured gain')
    return float(x)

@dataclass(frozen=True)
class GainPlan:
    owner:Memory
    context:str
    knots:tuple
    pins:tuple
    certs:tuple
    calibration_pin:str
    metrics:tuple
    qualified:bool
    _seal:str=field(default='',init=False,repr=False)

    def fingerprint(self):
        return hashparts('yellow.gain-envelope.v1',self.context,self.knots,self.pins,
                         self.owner._theta_pin,self.calibration_pin,self.metrics,self.qualified)
    def current(self):
        try:return bool(self._seal) and self._seal==self.fingerprint() and self.owner.theta.pin==self.owner._theta_pin and all(
            self.owner.memory_pin(self.context,k)==p and self.owner._cert.get((self.context,k)) is c
            for (_,k),p,c in zip(self.knots,self.pins,self.certs,strict=True))
        except (ValueError,TypeError,AttributeError,OverflowError):return False

    def bracket(self,g):
        t=gain(g);x=tuple(k[0] for k in self.knots)
        if t<x[0] or t>x[-1]:return None
        i=bisect.bisect_left(x,t)
        if i<len(x) and x[i]==t:return i,i,0.
        return i-1,i,(t-x[i-1])/(x[i]-x[i-1])

    def _predict(self,x,g):
        q=vector(x,self.owner.theta.width);b=self.bracket(g)
        if b is None:return 'outside_gain',None
        i,j,t=b
        # Both endpoints must independently support this physical cue, even for
        # a mixture; no wider envelope from interpolation.
        if i==j:
            r=self.owner.read(q,self.context,self.knots[i][1]);return r.status,r.vector
        u=self.owner.theta.basis;a=q@u
        for c in (self.certs[i],self.certs[j]):
            if np.linalg.norm(q)>c.max_norm or float((a@c.inv_gram)@a)>c.max_leverage:return 'outside_support',None
        R=(1.-t)*self.certs[i].matrix+t*self.certs[j].matrix
        try:return 'inferred_gain_candidate',vector(q+(a@R)@u.T,self.owner.theta.width)
        except ValueError:return 'outside_numeric',None

    def read(self,x,g):
        if not self.current():return 'stale',None
        if not self.qualified:return 'unqualified_gain_law',None
        r=self._predict(x,g)
        return r if self.current() else ('stale',None)

    @classmethod
    def compile(cls,memory,context,knots,calibration):
        if type(memory) is not Memory or type(knots) is not tuple or not 2<=len(knots)<=16 or type(calibration) is not tuple or not 16<=len(calibration)<=4096:raise ValueError('bounded actual gain anchors')
        context=name(context)
        if any(type(x) is not tuple or len(x)!=2 for x in knots):raise ValueError('gain and role')
        knots=tuple((gain(t),name(k)) for t,k in knots)
        if any(a[0]>=b[0] for a,b in zip(knots,knots[1:])) or len({k for _,k in knots})!=len(knots):raise ValueError('ordered distinct anchor roles')
        pins=[];certs=[]
        for t,k in knots:
            p=memory.memory_pin(context,k);c=memory._cert.get((context,k))
            if c is None or c.memory_pin!=p or c.theta_pin!=memory._theta_pin or not c.passed:return None
            pins.append(p);certs.append(c)
        seen=[set(),set(),set()];rows=[];buckets=[[] for _ in range(len(knots)-1)]
        for item in calibration:
            if type(item) is not tuple or len(item)!=2:raise ValueError('external gain validation pair')
            t,p=item;t=gain(t);p=canonical(p,memory.theta.width)
            if p.context!=context or not knots[0][0]<t<knots[-1][0] or any(t==g for g,_ in knots):raise ValueError('intermediate source in same context')
            for i,(v,old) in enumerate(((p.group,set(memory.theta.groups)|memory._fit_groups|memory._valid_groups),
                  (p.source,set(memory.theta.sources)|memory._fit_sources|memory._valid_sources),
                  (p.cue_pin,set(memory.theta.cue_pins)|memory._fit_cues|memory._valid_cues))):
                if v in old or v in seen[i]:raise ValueError('calibration overlap')
                seen[i].add(v)
            rows.append((t,p));idx=bisect.bisect_left([k[0] for k in knots],t)-1;buckets[idx].append((t,p))
        if any(len(x)<8 or len({g for g,_ in x})<2 for x in buckets):raise ValueError('at least eight independent observations across two gains per bracket')
        # Temporary unissued plan: no read permission; score calibration only.
        pin=hashparts('yellow.gain-calibration.v1',tuple(sorted((t,p.pin) for t,p in rows)))
        temp=cls(memory,context,knots,tuple(pins),tuple(certs),pin,(),False);metrics=[]
        for bucket in buckets:
            num=[];den=[];worst=[];refused=0
            for t,p in bucket:
                status,y=temp._predict(p.x,t);target=p.y-p.x;d=float(target@target)
                if y is None:refused+=1;continue
                error=float(np.sum((y-p.y)**2));num.append(error);den.append(d);worst.append(error/max(d,1e-8*float(p.x@p.x)+1e-15))
            rel=sum(num)/max(sum(den),1e-15);maximum=max(worst,default=1e30)
            metrics.append((len(bucket),refused,float(rel),float(maximum)))
        passed=all(v[1]==0 and v[2]<=.1 and v[3]<=.4 for v in metrics)
        out=cls(memory,context,knots,tuple(pins),tuple(certs),pin,tuple(metrics),bool(passed))
        object.__setattr__(out,'_seal',out.fingerprint())
        return out if out.current() else None
