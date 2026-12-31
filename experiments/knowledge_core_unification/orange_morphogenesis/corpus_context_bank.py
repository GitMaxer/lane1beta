"""Research owner for source-qualified corpus M, navigated by frozen cue.

Source documents are observed, not generated from desired labels. Fit
source prior and projection stay pinned; revocation of a fit source
blocks this owner. Current support contributions are integer cooccurrences.
Only affected rows are projected after a correction. No output/readout
injection. Process-local RLock + immutable receipt; not an archive.
"""
from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
import numpy as np
from scipy import sparse
from .benchmark_corpus_ppmi_geometry import prior,local_ppmi

def _digest_array(x):
    a=np.ascontiguousarray(x)
    return sha256(str(a.dtype).encode()+b'\0'+str(a.shape).encode()+b'\0'+a.tobytes()).hexdigest()

def packet_pin(source,rows):
    h=sha256(source.encode())
    for row in rows:
        a=np.asarray(row,dtype='<i4');h.update(len(a).to_bytes(8,'little'));h.update(a.tobytes())
    return h.hexdigest()

@dataclass(frozen=True)
class Packet:
    source:str
    rows:tuple
    pin:str
    @classmethod
    def observe(cls,source,rows):
        if not isinstance(source,str) or not source:raise ValueError('identified observed source')
        z=[]
        for row in rows:
            x=np.asarray(row)
            if x.ndim!=1 or x.dtype.kind not in 'iu' or np.any((x<-1)|(x>2**31-1)):raise ValueError('integral token coordinate')
            z.append(tuple(map(int,x)))
        z=tuple(z);return cls(source,z,packet_pin(source,z))

def contribution(packet,n,radius):
    if type(packet)is not Packet or type(packet.source)is not str or not packet.source or type(packet.rows)is not tuple or any(type(x)is not tuple or any(type(v)is not int or not -1<=v<=2**31-1 for v in x) for x in packet.rows) or packet.pin!=packet_pin(packet.source,packet.rows):raise ValueError('source packet integrity')
    u=[];v=[]
    for row in packet.rows:
        x=np.asarray(row,dtype=np.int64)
        if x.ndim!=1 or np.any((x<-1)|(x>=n)):raise ValueError('source token coordinate')
        for d in range(1,radius+1):
            if len(x)<=d:continue
            a,b=x[:-d],x[d:];valid=(a>=0)&(b>=0);a,b=a[valid],b[valid];u.extend((a,b));v.extend((b,a))
    if not u:return sparse.csr_matrix((n,n),dtype=np.int64)
    a=np.concatenate(u);b=np.concatenate(v);return sparse.coo_matrix((np.ones(len(a),dtype=np.int64),(a,b)),shape=(n,n)).tocsr()

@dataclass(frozen=True)
class CorpusReceipt:
    generation:str
    row:int
    cue_pin:str
    sources:tuple
    field_pin:str

class ContextBank:
    def __init__(self,keys,projection,fit,support,*,radius=3,exponent=.75,shift=0.,min_cos=.9999,min_margin=1e-5,min_sources=2):
        self._lock=RLock();self._keys=np.array(keys,dtype=np.float64,copy=True);self._projection=np.array(projection,dtype=np.float64,copy=True);self.n=len(self._keys)
        if self.n<2 or self._keys.shape!=(self.n,64) or self._projection.ndim!=2 or self._projection.shape[0]!=self.n or not np.isfinite(self._keys).all() or not np.isfinite(self._projection).all() or np.any(np.linalg.norm(self._keys,axis=1)<1e-12):raise ValueError('finite cue and context projection')
        self._keys/=np.linalg.norm(self._keys,axis=1,keepdims=True)
        if not 1<=radius<=8 or not 0<exponent<=1 or not 0<=shift<=16 or not -1<=min_cos<=1 or not 0<min_margin<=2 or min_sources<1:raise ValueError('bounded geometry policy')
        self._radius=radius;self._shift=shift;self._cos=min_cos;self._margin=min_margin;self._min_sources=min_sources
        self._fit={};self._support={};self._proof=[set() for _ in range(self.n)];self._retired=set();self._blocked=False;self._generation=0
        ref=sparse.csr_matrix((self.n,self.n),dtype=np.int64);current=ref.copy()
        for p in fit:
            if p.source in self._fit:raise ValueError('unique FIT source')
            ref+=contribution(p,self.n,radius);self._fit[p.source]=p
        if not self._fit:raise ValueError('observed FIT reference required')
        self._prior=prior(ref,exponent)
        for p in support:
            if p.source in self._fit or p.source in self._support:raise ValueError('independent source identity')
            d=contribution(p,self.n,radius);current+=d;self._support[p.source]=p
            for i in np.flatnonzero(np.diff(d.indptr)):self._proof[i].add(p.source)
        self._counts=current;self._fields=local_ppmi(current,self._prior,shift)@self._projection
        self._geometry=sha256((_digest_array(self._keys)+_digest_array(self._projection)+_digest_array(self._prior)+repr((radius,exponent,shift,min_cos,min_margin,min_sources))+repr(sorted((s,p.pin) for s,p in self._fit.items()))).encode()).hexdigest()
        self._keys.setflags(write=False);self._prior.setflags(write=False);self._projection.setflags(write=False)
        self._pin=self._make_pin()
    def _make_pin(self):
        return sha256(repr((self._geometry,self._generation,sorted((s,p.pin) for s,p in self._support.items()),sorted(self._retired),self._blocked)).encode()).hexdigest()
    def pin(self):
        with self._lock:return self._pin
    def _cue(self,cue):
        a=np.asarray(cue,dtype=np.float64)
        if a.shape!=(64,) or not np.isfinite(a).all() or np.linalg.norm(a)<1e-12:return None
        return a/np.linalg.norm(a)
    def admit(self,cue,*,expected_pin):
        with self._lock:
            if self._blocked or expected_pin!=self._pin:return None
            a=self._cue(cue)
            if a is None:return None
            scores=self._keys@a
            # Include unsupported keys in competition: don't substitute a
            # similar known term when the actual route has lost its source.
            top=np.argpartition(scores,-2)[-2:] if self.n>=2 else np.array([0])
            r=int(top[np.argmax(scores[top])]);second=float(np.min(scores[top])) if len(top)>1 else -1.
            if scores[r]<self._cos or scores[r]-second<self._margin or len(self._proof[r])<self._min_sources or not np.linalg.norm(self._fields[r])>1e-12:return None
            proofs=tuple(sorted((s,self._support[s].pin) for s in self._proof[r]))
            return CorpusReceipt(self._pin,r,_digest_array(a),proofs,_digest_array(self._fields[r]))
    def resolve(self,receipt,cue,*,expected_pin):
        with self._lock:
            c=self.admit(cue,expected_pin=expected_pin)
            return self._fields[c.row].copy() if c is not None and type(receipt)is CorpusReceipt and c==receipt else None
    def revoke(self,source,*,expected_pin):
        with self._lock:
            if expected_pin!=self._pin or self._blocked or source in self._retired:raise ValueError('stale or retired source')
            if source in self._fit:
                self._blocked=True;self._retired.add(source);self._generation+=1;self._pin=self._make_pin();return self._pin
            if source not in self._support:raise ValueError('current support required')
            p=self._support[source];d=contribution(p,self.n,self._radius);affected=np.flatnonzero(np.diff(d.indptr));counts=self._counts-d;counts.eliminate_zeros()
            if np.any(counts.data<0) or any(source not in self._proof[i] for i in affected):raise ValueError('inconsistent source ownership')
            changed=local_ppmi(counts[affected],self._prior,self._shift)@self._projection
            if not np.isfinite(changed).all():raise ValueError('invalid field correction')
            self._counts=counts;self._fields[affected]=changed
            for i in affected:self._proof[i].remove(source)
            del self._support[source];self._retired.add(source);self._generation+=1;self._pin=self._make_pin();return self._pin
    def add(self,p,*,expected_pin):
        with self._lock:
            if expected_pin!=self._pin or self._blocked or p.source in self._fit or p.source in self._support or p.source in self._retired:raise ValueError('stale or repeated source')
            d=contribution(p,self.n,self._radius);affected=np.flatnonzero(np.diff(d.indptr));counts=self._counts+d
            if np.any(counts.data<0):raise ValueError('integer count overflow')
            changed=local_ppmi(counts[affected],self._prior,self._shift)@self._projection
            if not np.isfinite(changed).all():raise ValueError('invalid field')
            self._counts=counts;self._fields[affected]=changed
            for i in affected:self._proof[i].add(p.source)
            self._support[p.source]=p;self._generation+=1;self._pin=self._make_pin();return self._pin
