"""Source-current pure 64D cue context composition. No physical receiver,
benchmark or data-loader dependency; contextual field is not observed fact.
"""
from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
import numpy as np
from .corpus_context_bank import ContextBank,_digest_array

@dataclass(frozen=True)
class Phrase:
    context_pin:str
    cue_pin:str
    coordinate_pin:str
    word_receipts:tuple
    field_pin:str

class ContextComposer:
    def __init__(self,bank,weights,*,width=None,block_size=None,prepared=False):
        if type(bank)is not ContextBank:raise ValueError('current corpus authority')
        self.bank=bank;self._weights=np.array(weights,dtype=np.float64,copy=True)
        if self._weights.shape!=(bank.n,) or not np.isfinite(self._weights).all() or np.any((self._weights<=0)|(self._weights>8)):raise ValueError('bounded frozen context weights')
        self.width=bank.projection_width() if width is None else width
        self.block_size=block_size;self.prepared=bool(prepared)
        if type(self.width)is not int or not 1<=self.width<=bank.projection_width() or (block_size is not None and (type(block_size)is not int or block_size<1 or self.width%block_size)):raise ValueError('bounded nested context width')
        self._weights.setflags(write=False);self.coordinate_pin=sha256((_digest_array(self._weights)+repr((self.width,self.block_size))).encode()).hexdigest();self._lock=RLock();self._cache={};self._pin=bank.pin()
    def pin(self):return self.bank.pin()
    def compose(self,cues,*,expected_pin):
        with self._lock:
            p=self.bank.pin()
            if p!=expected_pin:return None
            try:a=np.asarray(cues,dtype=np.float64)
            except (TypeError,ValueError):return None
            if a.ndim!=2 or a.shape[1]!=64 or not 1<=len(a)<=32 or not np.isfinite(a).all() or np.any(np.linalg.norm(a,axis=1)<1e-12):return None
            if self._pin!=p:self._cache.clear();self._pin=p
            cuepin=_digest_array(a)
            if cuepin in self._cache:
                r,v=self._cache[cuepin];return r,v.copy()
            fields=[];receipts=[]
            for row in a:
                q=(self.bank.admit_prepared if self.prepared else self.bank.admit)(row,expected_pin=p);receipts.append(q)
                if q is None:continue
                v=(self.bank.resolve_prefix_prepared if self.prepared else self.bank.resolve_prefix)(q,row,self.width,expected_pin=p)
                if v is None:return None
                if self.block_size is None:
                    norm=float(np.linalg.norm(v))
                    if norm<=1e-12:continue
                    fields.append(self._weights[q.row]*v/norm)
                else:
                    # Each block is its own fixed word contribution.
                    # Extending width cannot rescale earlier word blocks.
                    z=v.reshape(-1,self.block_size);norms=np.linalg.norm(z,axis=1,keepdims=True)
                    fields.append((self._weights[q.row]*z/np.maximum(norms,1e-12)).reshape(-1))
            if not fields or self.bank.pin()!=p:return None
            field=np.sum(fields,axis=0);norm=float(np.linalg.norm(field))
            if norm<=1e-12:return None
            field=field/norm;r=Phrase(p,cuepin,self.coordinate_pin,tuple(receipts),_digest_array(field))
            if len(self._cache)>=4096:self._cache.clear()
            self._cache[cuepin]=(r,field.copy());return r,field
    def resolve(self,r,cues,*,expected_pin):
        q=self.compose(cues,expected_pin=expected_pin)
        return q[1] if q is not None and type(r)is Phrase and q[0]==r else None

