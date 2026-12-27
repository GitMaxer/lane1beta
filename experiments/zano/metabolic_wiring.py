"""Isolated normalized metabolic recurrence reference, time in ms."""
import math


def step(x, energy, weights, drive, dt, tau=20., recovery=.01, cost=.02):
    n=len(x)
    if not n or len(energy)!=n or len(drive)!=n or len(weights)!=n or any(len(w)!=n for w in weights):
        raise ValueError('geometry')
    if not all(math.isfinite(v) for v in [dt,tau,recovery,cost,*x,*energy,*drive,*(v for w in weights for v in w)]) or dt<0 or tau<=0 or min(recovery,cost)<0 or any(not 0<=v<=1 for v in [*x,*energy]):
        raise ValueError('parameters')
    a=-math.expm1(-dt/tau)
    y=[]; e=[]
    for i in range(n):
        u=math.tanh(drive[i]+math.fsum(w*v for w,v in zip(weights[i],x)))
        target=energy[i]*max(0.,u)
        y.append((1-a)*x[i]+a*target)
        rate=recovery+cost*x[i]
        b=-math.expm1(-dt*rate)
        e.append((1-b)*energy[i]+b*recovery/rate if rate else energy[i])
    return y,e


def redistribute(weights, scores, budget, lr):
    """Fixed existing excitatory support; exponentiated allocation, not rewiring."""
    if len(weights)!=len(scores) or not weights or not all(math.isfinite(v) for v in [*weights,*scores,budget,lr]) or min(weights)<0 or budget<0 or lr<0:
        raise ValueError('parameters')
    logits=[math.log(w)+lr*s if w else -math.inf for w,s in zip(weights,scores)]
    m=max(logits)
    if not math.isfinite(m):
        raise ValueError('empty support or overflow')
    p=[math.exp(v-m) for v in logits]
    total=math.fsum(p)
    return [budget*(v/total) for v in p]
