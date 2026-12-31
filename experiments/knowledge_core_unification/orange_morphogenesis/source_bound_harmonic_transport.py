"""M406: source-current block-local qualification of shared HMT-64.
External provenance/group pins are supplied (not authenticated). Exact
canonical local before/after address aliases, independent of global row
name or other modules, cannot manufacture a transport law. Revoke source
selectively: only blocks depending on that observation become stale.
Transport is detached and carries exact sparse input/output witnesses;
it does not authorize native execution or replace legacy 64D embeddings.
"""
from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
from types import MappingProxyType
import numpy as np
from ziwago.core import harmonic_microzones as h

def _hex(p):return type(p)is str and len(p)==64 and all(c in '0123456789abcdef'for c in p)
def _pin(x):return sha256(repr(x).encode()).hexdigest()
def _frozen(x):
    a=np.ascontiguousarray(x);return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)
@dataclass(frozen=True)
class HarmonicObservation:
    source:str
    group:str
    provenance:str
    before:np.ndarray
    after:np.ndarray
    observed:tuple
    def pin(self):
        return _pin((self.source,self.group,self.provenance,self.before.tobytes(),self.after.tobytes(),self.observed))
    def local_content(self,m):
        if not self.observed[m]:raise ValueError('missing module has no content witness')
        return sha256(self.before[m].tobytes()+self.after[m].tobytes()).hexdigest()
def observe(source,group,provenance,before,after,observed):
    if any(type(x)is not str or not x for x in (source,group))or not _hex(provenance):raise ValueError('explicit source/group/provenance')
    a,b=np.asarray(before),np.asarray(after);mask=np.asarray(observed)
    if a.shape!=(8,5)or b.shape!=(8,5)or a.dtype.kind not in 'iu' or b.dtype.kind not in 'iu' or mask.shape!=(8,)or mask.dtype!=np.bool_ or not mask.any():raise ValueError('actual paired local observations')
    dummy=np.arange(5,dtype=np.uint8);a=h._canonical_bins(np.where(mask[:,None],a,dummy));b=h._canonical_bins(np.where(mask[:,None],b,dummy))
    return HarmonicObservation(source,group,provenance,_frozen(a),_frozen(b),tuple(map(bool,mask)))
def _validate(o):
    if type(o)is not HarmonicObservation or type(o.before)is not np.ndarray or type(o.after)is not np.ndarray or o.before.dtype!=np.uint8 or o.after.dtype!=np.uint8 or o.before.flags.writeable or o.after.flags.writeable or type(o.observed)is not tuple or any(type(v)is not bool for v in o.observed):raise ValueError('canonical immutable observation')
    x=observe(o.source,o.group,o.provenance,o.before,o.after,o.observed)
    if x.pin()!=o.pin():raise ValueError('noncanonical module observation')
@dataclass(frozen=True)
class ModuleTransportReceipt:
    owner:str
    module:int
    generation:str
    shift:int
    fit_pairs:int
    cal_pairs:int
    fit_margin:int
    cal_margin:int
    execution_permitted:bool=False
@dataclass(frozen=True)
class TransportedAddressFrame:
    owner:str
    input_pin:str
    modules:tuple
    generations:tuple
    bins:np.ndarray
    coordinates:np.ndarray
    payload_pin:str
    execution_permitted:bool=False

class SourceBoundHarmonicTransport:
    def __init__(self,fit,cal,*,min_pairs=2):
        f,c=tuple(fit),tuple(cal)
        if not f or not c or type(min_pairs)is not int or min_pairs<2:raise ValueError('independent source observation sets')
        for o in f+c:_validate(o)
        if {x.group for x in f}&{x.group for x in c}or len({x.source for x in f+c})!=len(f+c):raise ValueError('independent FIT/CAL groups and sources')
        self._source=MappingProxyType({x.source:x for x in f+c});self._lock=RLock();self._retired=set();self._dependencies={};aliases=set()
        for m in range(8):
            rows=[o for o in f+c if o.observed[m]];self._dependencies[m]=frozenset(o.source for o in rows)
            # A different row name or different unrelated module cannot
            # create another independent local observation.
            if len({o.group for o in rows})!=len(rows)or len({o.local_content(m)for o in rows})!=len(rows):aliases.add(m)
        def batch(rows):
            mask=np.asarray([o.observed for o in rows],bool)
            for m in aliases:mask[:,m]=False
            return h.PairBatch(tuple(o.source for o in rows),np.stack([o.before for o in rows]),np.stack([o.after for o in rows]),mask)
        law=h.calibrate_transport(batch(f),batch(c),min_pairs=min_pairs,min_overlap=5)
        self._owner=_pin(('source-bound-hmt-v1',h.GEOMETRY_ID,min_pairs,tuple(sorted((o.source,o.pin())for o in f)),tuple(sorted((o.source,o.pin())for o in c))))
        self._status=tuple('alias_refused'if m in aliases else e.status for m,e in enumerate(law.modules));self._receipts={}
        for m,e in enumerate(law.modules):
            if m not in aliases and e.status=='qualified':
                gen=_pin((self._owner,m,e.shift,tuple(sorted((a,self._source[a].pin())for a in self._dependencies[m]))))
                self._receipts[m]=ModuleTransportReceipt(self._owner,m,gen,int(e.shift),int(e.fit_pairs),int(e.validation_pairs),int(e.fit_margin),int(e.validation_margin))
    def pin(self):return self._owner
    def status(self,m):
        with self._lock:
            if type(m)is not int or not 0<=m<8:raise ValueError('module')
            return 'revoked'if self._dependencies[m]&self._retired else self._status[m]
    def receipt(self,m,*,expected_owner):
        with self._lock:
            if expected_owner!=self._owner:raise ValueError('current owner required')
            return self._receipts.get(m)if self.status(m)=='qualified'else None
    def verify_receipt(self,r,*,expected_owner):
        if type(r)is not ModuleTransportReceipt or r.execution_permitted is not False or type(r.module)is not int or type(r.shift)is not int or not 0<=r.module<8:return False
        with self._lock:
            try:current=self.receipt(r.module,expected_owner=expected_owner)
            except ValueError:return False
            return r==current
    def withdraw(self,source,*,expected_owner,expected_source):
        with self._lock:
            if expected_owner!=self._owner or source in self._retired or source not in self._source or self._source[source].pin()!=expected_source:raise ValueError('current exact source required')
            self._retired.add(source)
    def transport(self,bins,receipts,*,expected_owner):
        with self._lock:
            rows=tuple(receipts)
            if expected_owner!=self._owner or not rows or any(not self.verify_receipt(r,expected_owner=expected_owner)for r in rows)or len({r.module for r in rows})!=len(rows):raise ValueError('current independent module receipts required')
            A=h._canonical_bins(bins)
            if A.shape!=(8,5):raise ValueError('one actual canonical address witness')
            s=np.zeros(8,dtype=np.int64)
            for r in rows:s[r.module]=r.shift
            x=h.encode(A);B=h.shift_bins(A,s);y=h.rotate(x,s);direct=h.encode(B)
            if not np.allclose(y,direct,atol=1e-12,rtol=0):raise ValueError('sparse transport witness mismatch')
            modules=tuple(r.module for r in rows);gens=tuple(r.generation for r in rows);payload=_pin((B.tobytes(),y.tobytes(),modules,gens))
            return TransportedAddressFrame(self._owner,sha256(A.tobytes()).hexdigest(),modules,gens,_frozen(B),_frozen(y),payload)
    def verify(self,frame,bins,receipts,*,expected_owner):
        if type(frame)is not TransportedAddressFrame or frame.execution_permitted is not False or frame.owner!=self._owner or type(frame.bins)is not np.ndarray or type(frame.coordinates)is not np.ndarray or frame.bins.dtype!=np.uint8 or frame.coordinates.dtype!=np.float64:return False
        with self._lock:
            try:current=self.transport(bins,receipts,expected_owner=expected_owner)
            except ValueError:return False
            return (frame.input_pin,frame.modules,frame.generations,frame.payload_pin)==(current.input_pin,current.modules,current.generations,current.payload_pin) and np.array_equal(frame.bins,current.bins)and np.array_equal(frame.coordinates,current.coordinates)
