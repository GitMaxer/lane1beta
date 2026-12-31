"""Observed packed transport, independent factual authority remains P140 Reader."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from ..purple_vsa2_streamed_factor_search_p200.search import Search
from ..purple_vsa2_resonator_p192.resonator import bipolar
from ..purple_vsa2_fine_grain_checksum_p213.native import fine_code
from ..purple_vsa2_alias_geometry_p143.geometry import project
from ..purple_vsa2_open_set_factor_p210.native import certify
from ..purple_vsa2_sense_hkb_query_p127.bridge import Result
from ..purple_vsa2_alias_common_hkb_p140.bridge import Reader
from ..purple_vsa2_context_sense_p124.sense import _pin
from ..hmce.vsa2_projector.scoped_orientation_bank import input_pin

@dataclass(frozen=True)
class Receipt:
    source:str
    view:str
    generation:str
    width:int
    signal:bytes
    digest:str
    @classmethod
    def seal(cls,source,view,generation,width,signal):return cls(source,view,generation,width,signal,_pin(('P215',source,view,generation,width,sha256(signal).hexdigest())))
    def valid(self):return self==self.seal(self.source,self.view,self.generation,self.width,self.signal)

class Transport:
    def __init__(self,blocks,labels,pins,names,seed,width=256):
        if width not in (256,512):raise ValueError('qualified width')
        self.labels=tuple(tuple(x) for x in labels);self.arrays=tuple(np.stack([m[k] for k in keys]) for m,keys in zip(blocks,labels));self.pins=pins;self.names=names;self.seed=seed;self.width=width;self.g=width*3//4;self.h=width-self.g;rng=np.random.default_rng(seed+width);self.R=tuple(rng.normal(size=(64,self.g)) for _ in self.labels);self.books=tuple(np.concatenate((bipolar(a@r),np.stack([fine_code(v,self.h,seed,k) for v in a])),axis=1) for k,(a,r) in enumerate(zip(self.arrays,self.R)));self.search=Search(self.books)
        for a in (*self.arrays,*self.R,*self.books):a.flags.writeable=False
        self.pin=_pin(('P215-book',pins,names,seed,width,self.labels,tuple(sha256(a.astype('<f8').tobytes()).hexdigest() for a in self.arrays)))
    def code(self,view):
        v=np.frombuffer(view.canonical,dtype='<f8').reshape(5,64);q=np.stack([np.concatenate((bipolar(x@r),fine_code(x,self.h,self.seed,k))) for k,(x,r) in enumerate(zip(v,self.R))]);return np.prod(q,axis=0,dtype=np.int16)
    def issue(self,view,source):
        if view.status!='candidate_only':raise ValueError('qualified observation')
        return Receipt.seal(source,view.source_pin,self.pin,self.width,self.code(view).astype('<i2').tobytes())
    def candidate(self,receipt,view,source):
        if type(receipt) is not Receipt or not receipt.valid() or receipt.source!=source or receipt.view!=view.source_pin or receipt.generation!=self.pin or receipt.width!=self.width or len(receipt.signal)!=2*self.width:return None
        q=np.frombuffer(receipt.signal,dtype='<i2');
        if not np.isin(q,[-1,1]).all():return None
        k,hi,lo=self.search.solve(q)
        if k is None:return None
        bound=np.prod(np.stack([b[j] for b,j in zip(self.books,k)]),axis=0,dtype=np.int16)
        if int(bound[:self.g]@q[:self.g])<.5*self.g or int(bound[self.g:]@q[self.g:])<.5*self.h:return None
        # A re-sealed numeric substitution cannot acquire source authority.
        if not np.array_equal(q,self.code(view)) or not certify(view,receipt.view,self.arrays,k):return None
        return tuple(v[i] for v,i in zip(self.labels,k))

class Bridge:
    def __init__(self,transport,owner,registry):self.T=transport;self.reader=Reader.compile(owner,registry,expected_owner=owner.digest(),expected_schema=registry.digest())
    def read(self,owner,registry,G,L,D,S,J,A,N,v,sp,ctx,loc,receipt,*,expected_source,expected_pins,expected_names):
        T=self.T;R=self.reader
        if owner.digest()!=R.owner_sha:return Result('stale_owner','not_read')
        if registry.digest()!=R.schema_sha:return Result('stale_schema','not_read')
        if expected_pins!=T.pins or expected_names!=T.names or N.digest!=T.names:return Result('stale_transport','not_read')
        view=project(G,L,D,S,J,A,v,sp,ctx,expected_source=expected_source,expected_pins=expected_pins)
        if view.status!='candidate_only':return Result('no_query',view.status)
        k=T.candidate(receipt,view,expected_source)
        if k is None:return Result('transport_refused','candidate_only')
        # Original reader independently derives actor, scope, sense, HKB key;
        # packed candidate is never used to set a factual result.
        return R.read(owner,registry,G,L,D,S,J,A,N,v,sp,ctx,loc,expected_source=expected_source,expected_pins=expected_pins,expected_names=expected_names)
