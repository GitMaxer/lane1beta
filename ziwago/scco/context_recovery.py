"""I-31: bounded virtual origin-coordinate reconstruction, not physical replay.
The caller attests episode identity and correspondence of the re-observed cue.
Recalled spikes are hypotheses in origin coordinates, never historical facts.
No host, decoder, label, clock update or live bank write is performed here.
"""
from dataclasses import dataclass
import hashlib
import numpy as np


def _int(v):
    return type(v) is int and 0 <= v < 2**63-1


def _binary(x, width, max_ticks):
    a=np.asarray(x)
    if a.ndim!=2 or a.shape[1]!=width or not 1<=len(a)<=max_ticks or not np.all((a==0)|(a==1)):
        raise ValueError('invalid binary trace')
    return np.ascontiguousarray(a,dtype=np.uint8)


def _ages(last,tick,bands):
    age=tick-np.maximum(last,0)
    out=np.stack([(last>=0)&(age>=lo)&(age<hi) for lo,hi in zip((0,)+bands[:-1],bands)]).astype(np.uint8)
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class RecallEvidence:
    episode:int
    slot:int
    observed_start:int
    observed_end:int
    origin_start:int
    origin_end:int
    source_digest:str
    added_events:int
    age:np.ndarray


@dataclass(frozen=True)
class OriginTrace:
    episode:int
    start:int
    width:int
    frames:int
    segments:tuple
    bands:tuple
    _events:bytes
    _prior:bytes

    @classmethod
    def seal(cls,episode,start,events,prior,segments,*,bands=(12,36,96),max_width=4096,max_ticks=96):
        x=np.asarray(events); b=tuple(bands);s=tuple(tuple(v) for v in segments)
        if not _int(episode) or not _int(start) or x.ndim!=2 or not 1<=x.shape[1]<=max_width or not b or any(not _int(v) or v<1 or v>2**31 for v in b) or tuple(sorted(set(b)))!=b:
            raise ValueError('invalid trace identity/bands')
        x=_binary(x,x.shape[1],max_ticks);p=np.asarray(prior)
        if start+len(x)>=2**63-1 or p.dtype!=np.int64 or p.shape!=(x.shape[1],) or np.any((p!=-1)&((p<0)|(p>=start))):raise ValueError('invalid prior history')
        if not s or len(s)>8 or any(len(v)!=2 or not all(_int(i) for i in v) or not 0<=v[0]<v[1]<=len(x) or v[1]-v[0]>12 for v in s) or any(a[1]>z[0] for a,z in zip(s,s[1:])):raise ValueError('invalid segment addresses')
        return cls(episode,start,x.shape[1],len(x),s,b,x.tobytes(),p.tobytes())

    @property
    def end(self):return self.start+self.frames-1
    @property
    def payload_bytes(self):return len(self._events)+len(self._prior)
    def events(self):return np.frombuffer(self._events,dtype=np.uint8).reshape(self.frames,self.width)
    def _last(self,x):
        return np.maximum(np.frombuffer(self._prior,dtype=np.int64),np.where(x,np.arange(self.start,self.end+1,dtype=np.int64)[:,None],-1).max(0))
    def original(self):return _ages(self._last(self.events()),self.end,self.bands)

    def recover(self,episode,slot,observed_start,events,*,replace=False):
        """One query, <=12 ticks. Union by default; replacement diagnostic only.
        Assumes relative time within repeated sensory window is comparable.
        No modification of original trace, even if repeat conflicts with it.
        """
        if episode!=self.episode or not _int(episode) or not _int(slot) or slot>=len(self.segments) or not _int(observed_start) or observed_start<=self.end or type(replace) is not bool:raise ValueError('wrong episode/slot or recall clock')
        lo,hi=self.segments[slot];q=_binary(events,self.width,12)
        if len(q)!=hi-lo or observed_start+len(q)>=2**63-1:raise ValueError('invalid recall length/clock')
        x=self.events().copy();added=int(np.count_nonzero(q & (1-x[lo:hi])))
        x[lo:hi]=q if replace else x[lo:hi]|q
        return RecallEvidence(episode,slot,observed_start,observed_start+len(q)-1,self.start+lo,self.start+hi-1,hashlib.sha256(q.tobytes()).hexdigest(),added,_ages(self._last(x),self.end,self.bands))
