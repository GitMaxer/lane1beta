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
from .corpus_ppmi_primitives import prior,local_ppmi

from .knowledge_numeric_primitives import digest_array as _digest_array
from .packed_context_projection import PackedBipolarProjection,projection_digest,compact_sparse_project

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

@dataclass(frozen=True)
class PackedPacket:
    """Immutable little-endian token coordinates, not Python int objects."""
    source:str
    rows:tuple
    pin:str
    @classmethod
    def observe(cls,source,rows):
        if not isinstance(source,str) or not source:raise ValueError('identified observed source')
        z=[];h=sha256(source.encode())
        for row in rows:
            x=np.asarray(row)
            if x.ndim!=1 or x.dtype.kind not in 'iu' or np.any((x<-1)|(x>2**31-1)):raise ValueError('integral token coordinate')
            raw=np.asarray(x,dtype='<i4').tobytes();z.append(raw);h.update((len(raw)//4).to_bytes(8,'little'));h.update(raw)
        return cls(source,tuple(z),h.hexdigest())

def _packet_rows(packet):
    if type(packet.source)is not str or not packet.source or type(packet.rows)is not tuple:raise ValueError('source packet integrity')
    if type(packet)is Packet:
        if any(type(x)is not tuple or any(type(v)is not int or not -1<=v<=2**31-1 for v in x) for x in packet.rows) or packet.pin!=packet_pin(packet.source,packet.rows):raise ValueError('source packet integrity')
        return (np.asarray(row,dtype=np.int32) for row in packet.rows)
    if type(packet)is PackedPacket:
        h=sha256(packet.source.encode())
        for row in packet.rows:
            if type(row)is not bytes or len(row)%4:raise ValueError('packed source coordinates')
            h.update((len(row)//4).to_bytes(8,'little'));h.update(row)
        if h.hexdigest()!=packet.pin:raise ValueError('source packet integrity')
        return (np.frombuffer(row,dtype='<i4') for row in packet.rows)
    raise ValueError('source packet integrity')

def packet_content_pin(packet):
    """Exact token stream identity independent of source name and packing.

    This detects byte-identical renamed documents, not semantic duplicates
    or authenticated independent observers.
    """
    if type(packet)not in (Packet,PackedPacket):raise ValueError('source packet integrity')
    h=sha256(b'orange.corpus-content.v1\0')
    for row in _packet_rows(packet):
        a=np.asarray(row,dtype='<i4');h.update(len(a).to_bytes(8,'little'));h.update(a.tobytes())
    return h.hexdigest()

def contribution(packet,n,radius):
    if type(packet) not in (Packet,PackedPacket):raise ValueError('source packet integrity')
    u=[];v=[]
    for x in _packet_rows(packet):
        if x.ndim!=1 or np.any((x<-1)|(x>=n)):raise ValueError('source token coordinate')
        for d in range(1,radius+1):
            if len(x)<=d:continue
            a,b=x[:-d],x[d:];valid=(a>=0)&(b>=0);a,b=a[valid],b[valid];u.extend((a,b));v.extend((b,a))
    if not u:return sparse.csr_matrix((n,n),dtype=np.int64)
    a=np.concatenate(u);b=np.concatenate(v);return sparse.coo_matrix((np.ones(len(a),dtype=np.int64),(a,b)),shape=(n,n)).tocsr()

def project_rows(counts,prior0,projection,shift,*,block_rows=256):
    """Bound intermediate PPMI allocations; exact same row-local operator."""
    if type(block_rows)is not int or block_rows<1:raise ValueError('positive block size')
    field=np.empty((counts.shape[0],projection.shape[1]),dtype=np.float64)
    for i in range(0,len(field),block_rows):
        z=local_ppmi(counts[i:i+block_rows],prior0,shift)
        field[i:i+block_rows]=compact_sparse_project(z,projection) if type(projection)is PackedBipolarProjection else z@projection
    if not np.isfinite(field).all():raise ValueError('nonfinite projected field')
    return field

@dataclass(frozen=True)
class CorpusReceipt:
    generation:str
    row:int
    cue_pin:str
    sources:tuple
    field_pin:str

class ContextBank:
    def __init__(self,keys,projection,fit,support,*,radius=3,exponent=.75,shift=0.,min_cos=.9999,min_margin=1e-5,min_sources=2):
        self._lock=RLock();self._keys=np.array(keys,dtype=np.float64,copy=True);self._projection=projection if type(projection)is PackedBipolarProjection else np.array(projection,dtype=np.float64,copy=True);self.n=len(self._keys)
        key_norms=np.linalg.norm(self._keys,axis=1) if self._keys.ndim==2 else np.array([])
        if self.n<2 or self._keys.shape!=(self.n,64) or self._projection.ndim!=2 or self._projection.shape[0]!=self.n or not np.isfinite(self._keys).all() or not (self._projection.valid() if type(self._projection)is PackedBipolarProjection else np.isfinite(self._projection).all()) or not np.isfinite(key_norms).all()or np.any(key_norms<1e-12):raise ValueError('finite cue and context projection')
        self._keys/=key_norms[:,None]
        if type(radius)is not int or type(min_sources)is not int or not 1<=radius<=8 or not 0<exponent<=1 or not 0<=shift<=16 or not -1<=min_cos<=1 or not 0<min_margin<=2 or min_sources<1:raise ValueError('bounded geometry policy')
        self._radius=radius;self._exponent=exponent;self._shift=shift;self._cos=min_cos;self._margin=min_margin;self._min_sources=min_sources
        self._fit={};self._support={};self._content_pins={};self._proof=[set() for _ in range(self.n)];self._retired=set();self._blocked=False;self._generation=0;self._issued={}
        ref=sparse.csr_matrix((self.n,self.n),dtype=np.int64);current=ref.copy()
        pending=ref.copy()
        for i,p in enumerate(fit):
            if p.source in self._fit:raise ValueError('unique FIT source')
            pending+=contribution(p,self.n,radius);self._fit[p.source]=p;self._content_pins[p.source]=packet_content_pin(p)
            if (i+1)%32==0:ref+=pending;pending=sparse.csr_matrix(ref.shape,dtype=np.int64)
        ref+=pending;ref.sort_indices()
        if not self._fit:raise ValueError('observed FIT reference required')
        self._prior=prior(ref,exponent)
        pending=current.copy()
        for j,p in enumerate(support):
            if p.source in self._fit or p.source in self._support:raise ValueError('independent source identity')
            d=contribution(p,self.n,radius);pending+=d;self._support[p.source]=p;self._content_pins[p.source]=packet_content_pin(p)
            for i in np.flatnonzero(np.diff(d.indptr)):self._proof[i].add(p.source)
            if (j+1)%32==0:current+=pending;pending=sparse.csr_matrix(current.shape,dtype=np.int64)
        current+=pending;current.sort_indices()
        self._counts=current;self._fields=project_rows(current,self._prior,self._projection,shift)
        self._geometry=sha256((_digest_array(self._keys)+projection_digest(self._projection)+_digest_array(self._prior)+repr((radius,exponent,shift,min_cos,min_margin,min_sources))+repr(sorted((s,p.pin) for s,p in self._fit.items()))).encode()).hexdigest()
        self._keys.setflags(write=False);self._prior.setflags(write=False)
        if type(self._projection)is not PackedBipolarProjection:self._projection.setflags(write=False)
        self._pin=self._make_pin()
    def _make_pin(self):
        return sha256(repr((self._geometry,self._generation,sorted((s,p.pin) for s,p in self._support.items()),sorted(self._retired),self._blocked)).encode()).hexdigest()
    def pin(self):
        with self._lock:return self._pin
    def _cue(self,cue):
        a=np.asarray(cue,dtype=np.float64)
        if a.shape!=(64,) or not np.isfinite(a).all():return None
        norm=np.linalg.norm(a)
        if not np.isfinite(norm)or norm<1e-12:return None
        return a/norm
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
            receipt=CorpusReceipt(self._pin,r,_digest_array(a),proofs,_digest_array(self._fields[r]))
            if len(self._issued)>=1024 and receipt.cue_pin not in self._issued:self._issued.pop(next(iter(self._issued)))
            self._issued[receipt.cue_pin]=receipt
            return receipt
    def admit_prepared(self,cue,*,expected_pin):
        """Fast exact-cue repeat under process-owned current receipt cache."""
        with self._lock:
            if self._blocked or expected_pin!=self._pin:return None
            a=self._cue(cue)
            if a is None:return None
            q=self._issued.get(_digest_array(a))
            return q if q is not None and q.generation==self._pin else self.admit(cue,expected_pin=expected_pin)
    def resolve_prefix_prepared(self,receipt,cue,width,*,expected_pin):
        if type(width)is not int or not 1<=width<=self.projection_width():raise ValueError('bounded context width')
        with self._lock:
            if self._blocked or expected_pin!=self._pin or type(receipt)is not CorpusReceipt or receipt.generation!=self._pin:return None
            a=self._cue(cue)
            if a is None:return None
            q=self._issued.get(_digest_array(a))
            if q is None:return self.resolve_prefix(receipt,cue,width,expected_pin=expected_pin)
            return self._fields[q.row,:width].copy() if q==receipt else None
    def resolve(self,receipt,cue,*,expected_pin):
        with self._lock:
            c=self.admit(cue,expected_pin=expected_pin)
            return self._fields[c.row].copy() if c is not None and type(receipt)is CorpusReceipt and c==receipt else None
    def projection_width(self):return self._projection.shape[1]
    def diagnostic_prefix(self,width):
        """Hash numerical prefix only; independent rebuild verification."""
        if type(width)is not int or not 1<=width<=self.projection_width():raise ValueError('bounded context width')
        with self._lock:return _digest_array(self._fields[:,:width])
    def logical_arrays(self):
        with self._lock:return dict(keys=self._keys.nbytes,projection=self._projection.nbytes,fields=self._fields.nbytes,csr=self._counts.data.nbytes+self._counts.indices.nbytes+self._counts.indptr.nbytes,prior=self._prior.nbytes)
    def resolve_prefix(self,receipt,cue,width,*,expected_pin):
        """One source-current M, bounded prefix of its resident geometry.
        Receipt authenticates full field; a prefix is not an independent
        authority or permission to write a different width.
        """
        if type(width)is not int or not 1<=width<=self.projection_width():raise ValueError('bounded context width')
        with self._lock:
            c=self.admit(cue,expected_pin=expected_pin)
            return self._fields[c.row,:width].copy() if c is not None and type(receipt)is CorpusReceipt and c==receipt else None
    def revoke(self,source,*,expected_pin):
        with self._lock:
            if expected_pin!=self._pin or self._blocked or source in self._retired:raise ValueError('stale or retired source')
            if source in self._fit:
                self._blocked=True;self._retired.add(source);self._generation+=1;self._issued.clear();self._pin=self._make_pin();return self._pin
            if source not in self._support:raise ValueError('current support required')
            p=self._support[source];d=contribution(p,self.n,self._radius);affected=np.flatnonzero(np.diff(d.indptr));counts=self._counts-d;counts.eliminate_zeros()
            if np.any(counts.data<0) or any(source not in self._proof[i] for i in affected):raise ValueError('inconsistent source ownership')
            changed=project_rows(counts[affected],self._prior,self._projection,self._shift)
            if not np.isfinite(changed).all():raise ValueError('invalid field correction')
            self._counts=counts;self._fields[affected]=changed
            for i in affected:self._proof[i].remove(source)
            del self._support[source];del self._content_pins[source];self._retired.add(source);self._generation+=1;self._issued.clear();self._pin=self._make_pin();return self._pin
    def add(self,p,*,expected_pin):
        with self._lock:
            if expected_pin!=self._pin or self._blocked or p.source in self._fit or p.source in self._support or p.source in self._retired:raise ValueError('stale or repeated source')
            d=contribution(p,self.n,self._radius);cp=packet_content_pin(p);affected=np.flatnonzero(np.diff(d.indptr));counts=self._counts+d
            if np.any(counts.data<0):raise ValueError('integer count overflow')
            changed=project_rows(counts[affected],self._prior,self._projection,self._shift)
            if not np.isfinite(changed).all():raise ValueError('invalid field')
            self._counts=counts;self._fields[affected]=changed
            for i in affected:self._proof[i].add(p.source)
            self._support[p.source]=p;self._content_pins[p.source]=cp;self._generation+=1;self._issued.clear();self._pin=self._make_pin();return self._pin
    def diagnostic_state(self):
        """Hash complete numerical/current-source state, excluding generation.
        Verification only, no field readout or semantic key access.
        """
        with self._lock:
            c=self._counts.copy();c.sort_indices()
            return (_digest_array(c.data),_digest_array(c.indices),_digest_array(c.indptr),_digest_array(self._fields),sha256(repr(tuple(tuple(sorted((name,self._support[name].pin) for name in proof)) for proof in self._proof)).encode()).hexdigest())
    def replace(self,old_source,new_packet,*,expected_pin,expected_old):
        """Atomic observed-source swap, without exposing intermediate M.
        New source must be a distinct witnessed packet, not an old ID
        rewritten by caller. It need not describe the same semantic fact.
        """
        with self._lock:
            if expected_pin!=self._pin or self._blocked or old_source not in self._support or self._support[old_source].pin!=expected_old or type(new_packet) not in (Packet,PackedPacket) or new_packet.source in self._fit or new_packet.source in self._support or new_packet.source in self._retired:raise ValueError('stale or foreign swap')
            old=self._support[old_source];a=contribution(old,self.n,self._radius);b=contribution(new_packet,self.n,self._radius);cp=packet_content_pin(new_packet)
            ia=np.flatnonzero(np.diff(a.indptr));ib=np.flatnonzero(np.diff(b.indptr));affected=np.union1d(ia,ib);counts=self._counts-a+b;counts.eliminate_zeros();counts.sort_indices()
            if np.any(counts.data<0) or any(old_source not in self._proof[i] for i in ia):raise ValueError('invalid source swap')
            changed=project_rows(counts[affected],self._prior,self._projection,self._shift)
            if not np.isfinite(changed).all():raise ValueError('invalid source swap geometry')
            self._counts=counts;self._fields[affected]=changed
            for i in ia:self._proof[i].remove(old_source)
            for i in ib:self._proof[i].add(new_packet.source)
            del self._support[old_source];del self._content_pins[old_source];self._retired.add(old_source);self._support[new_packet.source]=new_packet;self._content_pins[new_packet.source]=cp;self._generation+=1;self._issued.clear();self._pin=self._make_pin();return self._pin
