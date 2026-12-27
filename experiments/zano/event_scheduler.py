"""Experimental scalar scheduler for monotone held-input relaxation."""
import heapq
import math
from lazy_physics import LazyState

class Scheduler:
    def __init__(self, states, threshold):
        if not math.isfinite(threshold): raise ValueError('threshold')
        self.states=list(states)
        self.threshold=threshold
        self.now=0
        self.queue=[]
        self.version=[0]*len(self.states)
        for i,s in enumerate(self.states):
            if s.tick!=0: raise ValueError('initial clock')
            self._schedule(i)

    def _schedule(self,i):
        s=self.states[i]; self.version[i]+=1
        x=s.read(self.now); h=self.threshold
        if x>=h or s.target<=h: return
        t=self.now+max(1,math.ceil(s.tau*math.log((s.target-x)/(s.target-h))))
        while s.read(t)<h: t+=1
        while t>self.now+1 and s.read(t-1)>=h: t-=1
        heapq.heappush(self.queue,(t,i,self.version[i]))

    def advance(self,tick):
        if type(tick) is not int or tick<self.now: raise ValueError('clock')
        out=[]
        while self.queue and self.queue[0][0]<=tick:
            t,i,v=heapq.heappop(self.queue)
            if v!=self.version[i]: continue
            self.states[i].advance(t)
            out.append((t,i))
        self.now=tick
        return out

    def event(self,tick,i,target):
        if type(i) is not int or not 0<=i<len(self.states) or not math.isfinite(target): raise ValueError('event')
        out=self.advance(tick)
        self.states[i].event(tick,target)
        self._schedule(i)
        return out
