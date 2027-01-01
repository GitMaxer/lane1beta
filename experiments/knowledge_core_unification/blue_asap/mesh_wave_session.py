"""Opt-in, read-only projection of continuous native event frames; not a simulator."""
from dataclasses import dataclass
from copy import copy
import numpy as np

@dataclass(frozen=True)
class Wave:
    owner: str
    query: str
    position: int
    start: int
    end: int
    frames: tuple

class Session:
    def __init__(self, owner, query, position, max_ticks):
        if not owner or not query or type(position) is not int or position < 0 or type(max_ticks) is not int or max_ticks < 1:
            raise ValueError('invalid scope')
        self.key=(owner,query,position)
        self.max_ticks=max_ticks
        self.frames=[]
        self.closed=False
    def add(self,w):
        if self.closed or (w.owner,w.query,w.position)!=self.key:
            raise ValueError('foreign or closed session')
        ids=tuple(int(f.tick_id) for f in w.frames)
        if w.end <= w.start or ids!=tuple(range(w.start+1,w.end+1)) or (self.frames and ids[0]!=int(self.frames[-1].tick_id)+1):
            raise ValueError('incomplete or noncontinuous native receipt')
        if len(self.frames)+len(ids)>self.max_ticks:
            raise ValueError('budget')
        for f in w.frames:
            if getattr(f,'mesh_activity',None) is None or getattr(f,'mesh_final_source',None) is None:
                raise ValueError('missing actual source or mesh activity')
        self.frames.extend(w.frames)
    def abort(self):
        self.frames.clear()
        self.closed=True
    def finish(self,last_output):
        if self.closed or not self.frames:
            raise ValueError('empty or closed session')
        out=copy(last_output)
        out.zone_event_frames=tuple(self.frames)
        self.abort()
        return out

def features(waves, bins=3, mode='ordered', rho=.5):
    a=np.asarray(waves,dtype=float)
    if a.ndim!=2 or len(a)==0 or bins<1 or not np.isfinite(a).all():
        raise ValueError('invalid event matrix')
    if mode=='last': a=np.broadcast_to(a[-1],a.shape)
    elif mode=='static': a=np.broadcast_to(a.mean(0),a.shape)
    elif mode=='reverse': a=a[::-1]
    elif mode=='recurrent':
        x=np.zeros_like(a[0]); b=[]
        for row in a:
            x=rho*x+(1-rho)*row; b.append(x)
        a=np.array(b)
    elif mode!='ordered': raise ValueError('unknown mode')
    pooled=np.stack([a[(i*len(a))//bins:((i+1)*len(a)+bins-1)//bins].mean(0) for i in range(bins)])
    d=pooled.ravel(); norm=np.linalg.norm(d)
    return np.r_[d/norm if norm else d, np.abs(pooled).mean(1)]
