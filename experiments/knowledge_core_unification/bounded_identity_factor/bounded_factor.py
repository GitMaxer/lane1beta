"""Detached bounded bit-packed current-source MAP factor cache. No runtime hook."""
from collections import OrderedDict
from pathlib import Path
import asyncio, hashlib, os, threading
import numpy as np
import hmce_identity_factor as h

DONOR_SHA = '624a38872cdaca12bb8999cc369e1d3dbde3290471e8351de267668a4da96d3b'

def _task():
    try: return asyncio.current_task()
    except RuntimeError: return None

class BoundedFactor(h.OpaqueIdentityFactor):
    """Owner-scoped opt-in arithmetic cache; authority remains exact pinned donor.

    Cache stores derived sign geometry only, not source proofs or output labels.
    Max entries and packed sign payload are bounded; Python allocator overhead and
    one returned raw factor/temporary array are not included in payload accounting.
    """
    def __setattr__(self,name,value):
        if name in ('binding','seed','dim','reference') and name in self.__dict__:
            raise AttributeError('fixed factor configuration')
        object.__setattr__(self,name,value)
    def __init__(self, binding, seed, dim, *, max_entries=128, max_bytes=65536):
        h.require(hashlib.sha256(Path(h.__file__).read_bytes()).hexdigest()==DONOR_SHA,'exact Wave6 donor')
        h.require(type(max_entries) is int and 1<=max_entries<=4096 and type(max_bytes) is int and 1<=max_bytes<=8388608,'bounded cache')
        super().__init__(binding,seed,dim)
        self._owner=(os.getpid(),threading.current_thread(),_task())
        self._packed=OrderedDict()
        self._slots=min(max_entries,max_bytes//((dim+7)//8))
        self._closed=False
        self._hit=self._miss=self._evicted=0
    def _live(self):
        h.require(not self._closed and self._owner==(os.getpid(),threading.current_thread(),_task()),'closed or foreign owner')
    def close(self):
        self._live();self._packed.clear();self._closed=True
    def stats(self):
        self._live();return dict(entries=len(self._packed),packed_payload_bytes=sum(len(v[0]) for v in self._packed.values()),digest_payload_bytes=32*len(self._packed),hits=self._hit,misses=self._miss,evictions=self._evicted)
    def set_reference(self,obs,pin):
        self._live();h.require(self.reference is None and not self._issued,'reference coordinate origin immutable before first issue');r=self._resolve(obs,pin);object.__setattr__(self,'reference',r.authorized_digest);return self.reference
    def issue(self,obs,pin):
        self._live()
        r=self._resolve(obs,pin)  # current exact source claim checks PRIOR to cache access
        key=(r.authorized_digest,self.reference)
        old=self._packed.get(key)
        if old is not None:
            packed,digest=old
            raw=(np.unpackbits(np.frombuffer(packed,dtype=np.uint8),bitorder='little',count=self.dim).astype(np.int8)*2-1).tobytes()
            h.require(hashlib.sha256(raw).digest()==digest,'derived factor corruption')
            self._packed.move_to_end(key);self._hit+=1
        else:
            v=h.atom(self.seed,self.dim,r.authorized_digest)
            if self.reference is not None:v*=h.atom(self.seed,self.dim,self.reference)
            raw=v.tobytes();digest=hashlib.sha256(raw).digest();self._miss+=1
            if self._slots:
                packed=np.packbits(v>0,bitorder='little').tobytes()
                if len(self._packed)>=self._slots:self._packed.popitem(last=False);self._evicted+=1
                self._packed[key]=(packed,digest)
        self._issued=True
        return h.FactorReceipt(self._seal,pin,obs.receipt_sha(),r.authorized_digest,r.pin_sha,self.reference,raw,digest.hex())
