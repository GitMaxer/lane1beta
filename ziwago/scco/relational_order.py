"""Bounded order-state bank. External clock; no labels or episode boundaries.
A pair has two mutually exclusive binary state ports, not LIF spikes.
Only calibration uses a dense directional count matrix. Frozen graph is sparse.
"""
import numpy as np

class OrderBank:
    def __init__(self,width,*,start_tick=0,horizon=96,budget=6,min_each=3,threshold=.18):
        if type(width)is not int or not 2<=width<=256 or type(start_tick)is not int or not 0<=start_tick<2**63-1 or type(horizon)is not int or not 1<=horizon<=4096 or type(budget)is not int or not 1<=budget<=width*(width-1)//2 or type(min_each)is not int or min_each<1 or not np.isfinite(threshold) or not 0<threshold<=1:raise ValueError('invalid order bank policy')
        self.width=width;self.start_tick=start_tick;self.next_tick=start_tick;self.horizon=horizon;self.budget=budget;self.min_each=min_each;self.threshold=threshold
        self.last=np.full(width,-1,np.int64);self.release=np.zeros(width);self.count=np.zeros((width,width),np.int64);self.graph=None;self.n=0
    def step(self,tick,events,release):
        x=np.asarray(events);r=np.asarray(release,dtype=float)
        if type(tick)is not int or tick!=self.next_tick or tick>=2**63-1 or x.shape!=(self.width,) or not np.all((x==0)|(x==1)) or r.shape!=x.shape or not np.all(np.isfinite(r)&(r>=0)&(r<=1)):raise ValueError('clock/events/release')
        x=x.astype(bool);age=tick-np.maximum(self.last,0);valid=(self.last>=self.start_tick)&(age<=self.horizon)&(age>0)
        if self.graph is None:
            src=np.flatnonzero(valid&~x);dst=np.flatnonzero(x)
            if len(src) and len(dst):self.count[np.ix_(src,dst)]+=(self.release[src,None]*r[None,dst]>=self.threshold)
            self.n+=1
        self.last[x]=tick;self.release[x]=r[x];stale=(self.last>=0)&(tick-np.maximum(self.last,0)>self.horizon);self.last[stale]=-1;self.release[stale]=0
        out=np.zeros(2*self.budget,np.uint8)
        if self.graph is not None:
            for k,(a,b) in enumerate(self.graph):
                if self.last[a]<self.start_tick or self.last[b]<self.start_tick or self.release[a]*self.release[b]<self.threshold:continue
                if self.last[a]<self.last[b]:out[2*k]=1
                elif self.last[b]<self.last[a]:out[2*k+1]=1
        self.next_tick+=1;out.setflags(write=False);return out
    def freeze(self):
        if self.graph is not None or not self.n:raise ValueError('freeze state')
        # Prefer pairs actually observed in both orders; rank the weaker direction.
        cand=[(min(int(self.count[a,b]),int(self.count[b,a])),a,b) for a in range(self.width) for b in range(a+1,self.width) if min(self.count[a,b],self.count[b,a])>=self.min_each]
        cand.sort(key=lambda c:(-c[0],c[1],c[2]));self.graph=tuple((a,b) for _,a,b in cand[:self.budget]);self.count=None;return self.graph
