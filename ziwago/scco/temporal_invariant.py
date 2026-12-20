"""I-23 experimental ordered-event relation bank, external host clock only.
No labels, episode boundaries, host writes, or native readout. Exact bounded
calibration counters (dense, not a sparse memory or throughput claim).
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Relation:
    source:int
    target:int
    bands:tuple

class TemporalRelations:
    def __init__(self,width,*,start_tick=0,bands=(5,12,36,72),budget=12,threshold=.18,min_trials=12,min_hits=4,min_lift=.04):
        if type(width)is not int or not 2<=width<=256 or type(start_tick)is not int or not 0<=start_tick<2**63-1:raise ValueError('width/clock')
        bands=tuple(bands)
        if not bands or len(bands)>8 or tuple(sorted(set(bands)))!=bands or any(type(v)is not int or not 1<=v<=4096 for v in bands):raise ValueError('bands')
        if type(budget)is not int or not 1<=budget<=width*(width-1) or type(min_trials)is not int or min_trials<1 or type(min_hits)is not int or min_hits<1 or not np.isfinite(threshold) or not 0<threshold<=1 or not np.isfinite(min_lift) or not 0<=min_lift<=1:raise ValueError('policy')
        self.width=width;self.start_tick=start_tick;self.next_tick=start_tick;self.bands=bands;self.budget=budget;self.threshold=threshold;self.min_trials=min_trials;self.min_hits=min_hits;self.min_lift=min_lift
        self.last=np.full(width,-1,np.int64);self.release=np.zeros(width,np.float64);self.n=0
        self.trials=np.zeros((len(bands),width),np.int64);self.hits=np.zeros((len(bands),width,width),np.int64);self.background=np.zeros(width,np.int64);self.graph=None;self.mode=None
    def _input(self,tick,events,release):
        x=np.asarray(events);r=np.asarray(release,dtype=np.float64)
        if type(tick)is not int or tick!=self.next_tick or tick>=2**63-1 or x.shape!=(self.width,) or not np.all((x==0)|(x==1)) or r.shape!=x.shape or not np.all(np.isfinite(r)&(r>=0)&(r<=1)):raise ValueError('external tick/binary events/release')
        return x.astype(bool),r
    def step(self,tick,events,release):
        x,r=self._input(tick,events,release);age=tick-np.maximum(self.last,0);valid=(self.last>=self.start_tick)&(age>0)&(age<=self.bands[-1]);dst=np.flatnonzero(x)
        out=np.zeros(self.budget,np.uint8)
        if self.graph is None:
            self.n+=1;self.background+=x
            for b,(lo,hi) in enumerate(zip((0,)+self.bands[:-1],self.bands)):
                src=np.flatnonzero(valid&(age>lo)&(age<=hi)&(self.release>=self.threshold));self.trials[b,src]+=1
                if len(src) and len(dst):
                    q=(self.release[src,None]*r[None,dst]>=self.threshold)&(src[:,None]!=dst[None,:]);self.hits[b][np.ix_(src,dst)]+=q
        else:
            for i,c in enumerate(self.graph):
                s,d=c.source,c.target
                # Qualification uses release at the actual earlier event, not current chemistry.
                if valid[s] and x[d] and self.release[s]*r[d]>=self.threshold:
                    band=int(np.searchsorted(self.bands,age[s],side='left'))
                    if band in c.bands:out[i]=1
        self.last[x]=tick;self.release[x]=r[x];stale=(self.last>=0)&(tick-self.last>self.bands[-1]);self.last[stale]=-1;self.release[stale]=0;self.next_tick+=1
        out.setflags(write=False);return out
    def freeze(self,mode='multi'):
        if self.graph is not None or not self.n or mode not in ('short','wide','multi'):raise ValueError('freeze policy/state')
        # Smoothed conditional lift versus unconditional target frequency. Exact
        # evidence, no sketch collisions. Multi demands two distinct trained age bands.
        bg=self.background/(self.n+4.);h=self.hits;t=self.trials
        lift=h/(t[:,:,None]+4.)-bg[None,None,:]
        ok=(h>=self.min_hits)&(t[:,:,None]>=self.min_trials)&(lift>=self.min_lift)
        scores=[]
        for s in range(self.width):
            for d in range(self.width):
                if s==d:continue
                if mode=='multi':
                    good=np.flatnonzero(ok[:,s,d]);
                    if len(good)<2:continue
                    strength=sorted((float(lift[b,s,d])*np.sqrt(h[b,s,d]) for b in good),reverse=True)[1]
                    # Generalize to intermediate and longer gaps in the declared finite horizon.
                    accepted=tuple(range(len(self.bands)))
                else:
                    inds=[0] if mode=='short' else list(range(len(self.bands)))
                    hits=int(h[inds,s,d].sum());trials=int(t[inds,s].sum());l=hits/(trials+4.)-bg[d]
                    if hits<self.min_hits or trials<self.min_trials or l<self.min_lift:continue
                    strength=float(l)*np.sqrt(hits);accepted=tuple(inds)
                scores.append((strength,s,d,accepted))
        scores.sort(key=lambda z:(-z[0],z[1],z[2]));self.graph=tuple(Relation(s,d,a) for _,s,d,a in scores[:self.budget]);self.mode=mode
        # Calibration arrays are not retained in the frozen runtime.
        self.trials=self.hits=self.background=None
        return self.graph
