import math

class ClosedLoop:
    """Two-node delayed recurrent reference; external teacher, 1 ms ticks."""
    def __init__(self, delay=3, lr=.01):
        if type(delay) is not int or delay<1 or not 0<=lr<=1: raise ValueError('configuration')
        self.history=[0.]*delay
        self.x=0.; self.weight=.2; self.energy=1.; self.trace=0.; self.lr=lr
    def tick(self, pre, target=None, da=1.):
        if not all(math.isfinite(v) and 0<=v<=1 for v in (pre,da)) or (target is not None and not 0<=target<=1): raise ValueError('input')
        delivered=self.history.pop(0); self.history.append(pre)
        old=self.x
        self.x+=(-math.expm1(-1/20))*(self.energy*math.tanh(self.weight*delivered)-self.x)
        self.trace+=(-math.expm1(-1/20))*(delivered-self.trace)
        delta=0. if target is None else self.lr*da*self.energy*self.trace*(target-self.x)
        w=min(1.,max(0.,self.weight+delta))
        self.energy=max(0.,min(1.,self.energy+.01*(1-self.energy)-.02*old*self.energy-.1*abs(w-self.weight)))
        self.weight=w
        return self.x
