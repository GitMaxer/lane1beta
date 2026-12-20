"""I-36: finite contextual action memory. No regime labels or unexecuted rewards.
A frozen binary sensory proxy is supplied by the caller. Tables are conditional
reward models, not assertions about the causal identity of neural sources.
"""
from dataclasses import dataclass
import numpy as np
from math import comb
from .action_genesis import ActionOutcome

@dataclass(frozen=True)
class Profile:
    means: tuple
    @classmethod
    def fit(cls, rows):
        n=np.zeros((2,2),int); s=n.copy()
        for x,a,r in rows:
            if any(type(v) is not int or v not in (0,1) for v in (x,a,r)):raise ValueError('binary receipt')
            n[x,a]+=1;s[x,a]+=r
        return cls(tuple(tuple(float(v) for v in row) for row in (s+1)/(n+2)))
    def p(self,x,a):return float(np.clip(self.means[x][a],.1,.9))
    def action(self,x):return int(self.means[x][1]>self.means[x][0])
    def ll(self,rows):return sum(np.log(self.p(x,a) if r else 1-self.p(x,a)) for x,a,r in rows)

def action_null_p(rows):
    """Exact conditional enumeration of reward allocations within each proxy.
    Statistic: sum of absolute two-action mean contrasts. Requires conditional
    exchangeability; this is not assured in feedback-coupled neural trajectories.
    """
    n=np.zeros((2,2),int);h=n.copy()
    for x,a,r in rows:n[x,a]+=1;h[x,a]+=r
    if n.min()<2:return 1.
    def contrast(x,k):
        n0,n1=map(int,n[x]);s=int(h[x].sum());return abs(k/n0-(s-k)/n1)
    observed=sum(contrast(x,int(h[x,0])) for x in range(2));choices=[]
    for x in range(2):
        n0,n1=map(int,n[x]);s=int(h[x].sum());den=comb(n0+n1,s)
        choices.append([(contrast(x,k),comb(n0,k)*comb(n1,s-k)/den) for k in range(max(0,s-n1),min(n0,s)+1)])
    return min(1.,sum(p*q for d,p in choices[0] for e,q in choices[1] if d+e>=observed-1e-12))

class ContextMemory:
    """One pending action, monotonic receipts, bounded profiles and probe buffer.
    Detector is a CUSUM heuristic against Bernoulli .5, not a calibrated test.
    Probes are balanced within observed proxy; all outcomes are external.
    Retained profiles immutable. Reset comparison uses same policy with one slot.
    """
    def __init__(self,initial,seed,*,capacity=2,budget=96,threshold=3.,probe_min=12,probe_max=24,alpha=None):
        if type(initial) is not Profile or capacity not in (1,2) or type(budget)is not int or budget<0 or not 0<threshold or not 4<=probe_min<=probe_max<=64:raise ValueError('policy')
        if alpha is not None and not 0<alpha<=1:raise ValueError('alpha')
        self.alpha=alpha;self.profiles=[initial];self.active=0;self.capacity=capacity;self.budget=budget;self.threshold=threshold;self.probe_min=probe_min;self.probe_max=probe_max;self.rng=np.random.default_rng(seed);self.pending=None;self.last_ep=-1;self.last_tick=-1;self.cusum=0.;self.probing=False;self.rows=[];self.spent=0;self.events=[];self.counts=np.zeros((2,2),int)
    def decide(self,episode,tick,x):
        if self.pending is not None or any(type(v)is not int for v in (episode,tick,x)) or episode<=self.last_ep or tick<=self.last_tick or x not in (0,1):raise ValueError('decision')
        probing=self.probing and self.spent<self.budget
        if probing:
            c=self.counts[x];a=int(self.rng.integers(2)) if c[0]==c[1] else int(c.argmin())
        else:a=self.profiles[self.active].action(x)
        self.pending=(episode,tick,x,a,probing);return a
    def resolve(self,o):
        if self.pending is None or type(o)is not ActionOutcome:raise ValueError('external receipt')
        ep,t,x,a,probe=self.pending
        if any(type(v)is not int for v in (o.episode,o.tick,o.action,o.reward)) or (o.episode,o.action)!=(ep,a) or o.tick<=t or o.reward not in (0,1):raise ValueError('receipt mismatch')
        self.pending=None;self.last_ep=ep;self.last_tick=o.tick
        if probe:
            self.spent+=1;self.rows.append((x,a,o.reward));self.counts[x,a]+=1;n=len(self.rows)
            if n>=self.probe_min and self.counts.min()>=2:
                ll=np.array([p.ll(self.rows) for p in self.profiles]);i=int(ll.argmax());runner=max([-n*np.log(2)]+[v for j,v in enumerate(ll) if j!=i]);
                if ll[i]-runner>=2.5:
                    self.active=i;self._finish(ep,'reuse',n);return
            if n>=self.probe_max or self.spent>=self.budget:
                p=Profile.fit(self.rows);effect=max(abs(row[1]-row[0]) for row in p.means)
                if self.counts.min()>=2 and effect>=.2 and (self.alpha is None or action_null_p(self.rows)<=self.alpha):
                    if len(self.profiles)<self.capacity:self.profiles.append(p);self.active=len(self.profiles)-1
                    else:self.profiles[self.active]=p
                    self._finish(ep,'acquire',n)
                else:self._finish(ep,'defer',n)
            return
        p=self.profiles[self.active].p(x,a);lik=p if o.reward else 1-p
        self.cusum=max(0.,self.cusum+float(np.log(.5/lik)))
        if self.cusum>=self.threshold and self.spent<self.budget:
            self.probing=True;self.rows=[];self.counts.fill(0);self.events.append(dict(episode=ep,event='detect',slot=self.active,spent=self.spent))
    def _finish(self,ep,kind,n):
        self.events.append(dict(episode=ep,event=kind,slot=self.active,probes=n,spent=self.spent));self.rows=[];self.counts.fill(0);self.probing=False;self.cusum=0.
