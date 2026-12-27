"""Held-input monotone scheduler with bounded search over integer ticks.

No native event skip authorization. Scheduler owns its states; changes enter
through event(), so a previously scheduled crossing cannot become stale via
an external state alias.
"""
import copy
import heapq
import math
from lazy_physics import LazyState,MAX_TICK,validate_tick

class Scheduler:
    def __init__(self,states,threshold):
        if not math.isfinite(threshold): raise ValueError('threshold')
        states=list(states)
        if any(not isinstance(s,LazyState) or s.tick!=0 for s in states):
            raise ValueError("initial clock")
        self._states=[LazyState(s.value,s.target,s.tau) for s in states]
        self._threshold=threshold
        self._now=0
        self._queue=[]
        self._version=[0]*len(self._states)
        for i in range(len(self._states)):
            self._schedule(i)

    @property
    def states(self): return copy.deepcopy(self._states)

    @property
    def threshold(self): return self._threshold

    @property
    def now(self): return self._now

    @property
    def queue(self): return tuple(self._queue)

    @property
    def version(self): return tuple(self._version)

    def _schedule(self,i):
        s=self._states[i]; self._version[i]+=1
        x=s.read(self.now); h=self.threshold
        if x>=h or s.target<=h or self.now==MAX_TICK: return
        # Find first crossing in the finite representable clock domain.
        # Doubling + binary search requires at most 106 monotone reads,
        # regardless of time constant or closeness to threshold.
        lo=self.now; step=1
        hi=min(MAX_TICK,lo+step)
        while s.read(hi)<h:
            if hi==MAX_TICK: return
            lo=hi; step*=2; hi=min(MAX_TICK,lo+step)
        while hi-lo>1:
            mid=(hi+lo)//2
            if s.read(mid)>=h: hi=mid
            else: lo=mid
        heapq.heappush(self._queue,(hi,i,self._version[i]))

    def advance(self,tick):
        validate_tick(tick,self.now)
        out=[]
        while self._queue and self._queue[0][0]<=tick:
            t,i,v=heapq.heappop(self._queue)
            if v!=self._version[i]: continue
            self._states[i].advance(t)
            out.append((t,i))
        self._now=tick
        return out

    def event(self,tick,i,target):
        if type(i) is not int or not 0<=i<len(self._states) or not math.isfinite(target): raise ValueError("event")
        validate_tick(tick,self.now)
        out=self.advance(tick)
        self._states[i].event(tick,target)
        self._schedule(i)
        return out
