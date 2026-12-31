"""Shared tri qualification with immutable source generation and live name witnesses."""
from hashlib import sha256
import numpy as np
from ..purple_vsa2_packed_hkb_bridge_p215.bridge import Receipt
from ..purple_vsa2_shared_tri_search_p226.search import Shared
from ..purple_vsa2_resonator_p192.resonator import bipolar
from ..purple_vsa2_fine_grain_checksum_p213.native import fine_code,check_code
from ..purple_vsa2_open_set_factor_p210.native import certify
from ..purple_vsa2_context_sense_p124.sense import _pin
from ..purple_vsa2_compositional_source_p113.composition import Memory

class Transport:
    def __init__(self,blocks,labels,pins,names,seed,width=256,previous=None):
        if width not in (256,512) or type(names) is not Memory:raise ValueError('qualified source register')
        self.labels=tuple(tuple(x) for x in labels);self.arrays=tuple(np.stack([m[k] for k in keys]) for m,keys in zip(blocks,labels));self.pins=pins;self.names=names.digest;self.seed=seed;self.width=width;self.g=width//2;self.h=width//4;rng=np.random.default_rng(seed+width);self.R=tuple(rng.normal(size=(64,self.g)) for _ in self.labels);self.books=tuple(np.concatenate((bipolar(a@r),np.stack([fine_code(v,self.h,seed,k) for v in a]),np.stack([check_code(v,self.h,seed,k) for v in a])),axis=1) for k,(a,r) in enumerate(zip(self.arrays,self.R)));self.search=Shared(self.books)
        qualified=set()
        for row in names.rows:
            if row.kind=='predicate' and names.read('predicate',row.view)==row.label:qualified.add(row.label)
        self.active=frozenset(qualified)
        for a in (*self.arrays,*self.R,*self.books):a.flags.writeable=False
        self.pin=_pin(('P227-tri-book',pins,self.names,seed,width,self.labels,tuple(sorted(self.active)),tuple(sha256(a.astype('<f8').tobytes()).hexdigest() for a in self.arrays)))
        if previous is not None:
            if type(previous) is not Transport or previous.pins!=pins or previous.seed!=seed or previous.width!=width or any(tuple(a[:len(b)])!=b or not np.array_equal(x[:len(y)],y) for a,b,x,y in zip(self.labels,previous.labels,self.books,previous.books)):raise ValueError('unsupported source lineage')
    def code(self,view):
        v=np.frombuffer(view.canonical,dtype='<f8').reshape(5,64);q=np.stack([np.concatenate((bipolar(x@r),fine_code(x,self.h,self.seed,k),check_code(x,self.h,self.seed,k))) for k,(x,r) in enumerate(zip(v,self.R))]);return np.prod(q,axis=0,dtype=np.int16)
    def issue(self,view,source):
        if view.status!='candidate_only':raise ValueError('qualified observation')
        return Receipt.seal(source,view.source_pin,self.pin,self.width,self.code(view).astype('<i2').tobytes())
    def candidate(self,receipt,view,source):
        if type(receipt) is not Receipt or not receipt.valid() or receipt.source!=source or receipt.view!=view.source_pin or receipt.generation!=self.pin or receipt.width!=self.width or len(receipt.signal)!=2*self.width:return None
        q=np.frombuffer(receipt.signal,dtype='<i2')
        if not np.isin(q,[-1,1]).all() or not np.array_equal(q,self.code(view)):return None
        a,b=self.search.qualified(q)
        if a is not None and b is not None and a!=b:return None
        k=a if a is not None else b
        if k is None or not certify(view,receipt.view,self.arrays,k):return None
        values=tuple(v[i] for v,i in zip(self.labels,k))
        if values[0] not in self.active or values[1] not in self.active:return None
        return values
