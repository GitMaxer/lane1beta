"""Scalar reference for exact held-input relaxation, not a Flat executor."""
import math

MAX_TICK=2**53-1

def validate_tick(tick,minimum=0):
    if type(tick) is not int or not minimum<=tick<=MAX_TICK:
        raise ValueError("clock")

class LazyState:
    def __init__(self,value,target,tau):
        if not all(map(math.isfinite,(value,target,tau))) or tau<=0:
            raise ValueError("state")
        self.value=value
        self.target=target
        self.tau=tau
        self.tick=0
        self.updates=0

    def read(self,tick):
        validate_tick(tick,self.tick)
        if tick==self.tick:
            return self.value
        a=-math.expm1(-(tick-self.tick)/self.tau)
        return (1-a)*self.value+a*self.target

    def advance(self,tick):
        value=self.read(tick)
        if tick!=self.tick:
            self.value=value
            self.tick=tick
            self.updates+=1
        return value

    def event(self,tick,target):
        if not math.isfinite(target):
            raise ValueError("target")
        self.advance(tick)
        self.target=target
        return self.value
