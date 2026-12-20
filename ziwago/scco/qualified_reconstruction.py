"""I-32: provenance-separated sparse observations and qualified virtual recall.
Calibration is agreement with recorded external events, NOT truth of unobserved past.
Only the trusted acquisition driver can attest source identity. No host writes.
"""
from dataclasses import dataclass
import hashlib
import numpy as np
from .context_recovery import OriginTrace, _binary, _int, _ages


def _namespace(stream,generation):
    if not isinstance(stream,str) or not stream or len(stream)>128 or not _int(generation):
        raise ValueError('invalid stream/generation')


def _encode(x):
    # Use sparse flat uint32 indices where smaller; otherwise packed bits.
    ids=np.flatnonzero(x).astype('<u4');bits=np.packbits(x.ravel(),bitorder='little').tobytes()
    return ('indices',ids.tobytes()) if ids.nbytes<=len(bits) else ('bits',bits)


def _decode(codec,data,shape):
    n=int(np.prod(shape))
    if codec=='indices':
        ids=np.frombuffer(data,dtype='<u4');x=np.zeros(n,np.uint8);x[ids]=1
    elif codec=='bits':x=np.unpackbits(np.frombuffer(data,dtype=np.uint8),bitorder='little',count=n)
    else:raise ValueError('unknown codec')
    return x.reshape(shape)


def _immutable(x):
    a=np.ascontiguousarray(x);return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)

@dataclass(frozen=True)
class ObservedEpisode:
    stream:str
    generation:int
    episode:int
    start:int
    width:int
    frames:int
    segments:tuple
    bands:tuple
    codec:str
    payload:bytes
    prior:bytes

    @classmethod
    def seal(cls,stream,generation,episode,start,events,prior,segments,*,bands=(12,36,96)):
        _namespace(stream,generation)
        t=OriginTrace.seal(episode,start,events,prior,segments,bands=bands)
        codec,payload=_encode(t.events())
        return cls(stream,generation,episode,start,t.width,t.frames,t.segments,t.bands,codec,payload,t._prior)
    @property
    def end(self):return self.start+self.frames-1
    @property
    def payload_bytes(self):return len(self.payload)+len(self.prior)
    def events(self):return _decode(self.codec,self.payload,(self.frames,self.width))
    def last(self,x):
        return np.maximum(np.frombuffer(self.prior,dtype=np.int64),np.where(x,np.arange(self.start,self.end+1,dtype=np.int64)[:,None],-1).max(0))
    def original(self):return _immutable(_ages(self.last(self.events()),self.end,self.bands))
    def digest(self):
        h=hashlib.sha256(repr((self.stream,self.generation,self.episode,self.start,self.width,self.frames,self.segments,self.bands,self.codec)).encode())
        h.update(self.payload);h.update(self.prior);return h.hexdigest()

@dataclass(frozen=True)
class ExternalRepeat:
    stream:str
    generation:int
    episode:int
    slot:int
    start:int
    frames:int
    width:int
    payload:bytes
    @classmethod
    def seal(cls,trace,slot,start,events):
        if type(trace) is not ObservedEpisode or not _int(slot) or slot>=len(trace.segments) or not _int(start) or start<=trace.end:
            raise ValueError('invalid external repeat identity')
        lo,hi=trace.segments[slot];q=_binary(events,trace.width,12)
        if len(q)!=hi-lo or start+len(q)>=2**63-1:raise ValueError('invalid external repeat window')
        return cls(trace.stream,trace.generation,trace.episode,slot,start,len(q),trace.width,q.tobytes())
    def events(self):return np.frombuffer(self.payload,dtype=np.uint8).reshape(self.frames,self.width)
    def digest(self):
        h=hashlib.sha256(repr((self.stream,self.generation,self.episode,self.slot,self.start,self.frames,self.width)).encode());h.update(self.payload);return h.hexdigest()


def _pair(trace,repeat):
    if type(trace) is not ObservedEpisode or type(repeat) is not ExternalRepeat:
        raise ValueError('only externally observed pair accepted')
    if (trace.stream,trace.generation,trace.episode,trace.width)!=(repeat.stream,repeat.generation,repeat.episode,repeat.width) or not _int(repeat.slot) or repeat.slot>=len(trace.segments) or not _int(repeat.start) or repeat.start<=trace.end:
        raise ValueError('mismatched observation provenance')
    lo,hi=trace.segments[repeat.slot];q=repeat.events()
    if len(q)!=hi-lo or not np.all((q==0)|(q==1)):raise ValueError('invalid pair')
    return lo,hi,q

@dataclass(frozen=True)
class QualifiedHypothesis:
    stream:str
    generation:int
    episode:int
    slot:int
    origin_start:int
    recall_start:int
    trace_digest:str
    repeat_digest:str
    proposed:int
    admitted:int
    # Bytes are immutable. Never accepted by the external evidence accumulator.
    age:np.ndarray
    admitted_mask:np.ndarray

@dataclass(frozen=True)
class ReliabilityMap:
    stream:str
    generation:int
    width:int
    slots:int
    last_episode:tuple
    last_tick:tuple
    counts:bytes
    hits:bytes
    min_support:int
    threshold:float
    @property
    def payload_bytes(self):return len(self.counts)+len(self.hits)
    def eligible(self,slot):
        n=np.frombuffer(self.counts,dtype='<u4').reshape(self.slots,self.width)[slot]
        h=np.frombuffer(self.hits,dtype='<u4').reshape(self.slots,self.width)[slot]
        return (n>=self.min_support)&((h.astype(float)+1)/(n.astype(float)+2)>=self.threshold)
    def reconstruct(self,trace,repeat):
        lo,hi,q=_pair(trace,repeat);s=repeat.slot
        if (trace.stream,trace.generation,trace.width)!=(self.stream,self.generation,self.width) or s>=self.slots or trace.episode<=self.last_episode[s] or trace.start<=self.last_tick[s]:
            raise ValueError('stale or cross-generation reliability')
        x=trace.events();novel=q.astype(bool)&~x[lo:hi].astype(bool);admitted=novel&self.eligible(s)[None,:]
        x[lo:hi]|=admitted.astype(np.uint8)
        return QualifiedHypothesis(trace.stream,trace.generation,trace.episode,s,trace.start+lo,repeat.start,trace.digest(),repeat.digest(),int(novel.sum()),int(admitted.sum()),_immutable(_ages(trace.last(x),trace.end,trace.bands)),_immutable(admitted))

class ExternalCalibration:
    """Finite, chronological evidence accumulator, no internal feedback interface.
    Per-slot watermarks permit independently restored matched repeat branches.
    Driver must attest that input objects are real observations, not synthesized.
    """
    def __init__(self,stream,generation,width,slots=2,*,max_pairs=64,min_support=4,threshold=.25):
        _namespace(stream,generation)
        if any(type(x) is not int or x<1 for x in (width,slots,max_pairs,min_support)) or width>4096 or slots>8 or max_pairs>4096 or not np.isfinite(threshold) or not 0<=threshold<=1:raise ValueError('invalid calibration bounds')
        self.stream=stream;self.generation=generation;self.width=width;self.slots=slots;self.max_pairs=max_pairs;self.min_support=min_support;self.threshold=float(threshold)
        self._counts=np.zeros((slots,width),dtype='<u4');self._hits=self._counts.copy();self._episodes=[-1]*slots;self._ticks=[-1]*slots;self.pairs=0
    def observe(self,trace,repeat):
        lo,hi,q=_pair(trace,repeat);s=repeat.slot
        if (trace.stream,trace.generation,trace.width)!=(self.stream,self.generation,self.width) or s>=self.slots or trace.episode<=self._episodes[s] or trace.start<=self._ticks[s] or self.pairs>=self.max_pairs:raise ValueError('stale, duplicate or exhausted calibration')
        self._counts[s]+=q.sum(0,dtype=np.uint32);self._hits[s]+=(q&trace.events()[lo:hi]).sum(0,dtype=np.uint32)
        self._episodes[s]=trace.episode;self._ticks[s]=repeat.start+repeat.frames-1;self.pairs+=1
    def freeze(self):
        return ReliabilityMap(self.stream,self.generation,self.width,self.slots,tuple(self._episodes),tuple(self._ticks),self._counts.tobytes(),self._hits.tobytes(),self.min_support,self.threshold)
