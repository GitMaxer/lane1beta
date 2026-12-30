"""P2 exact length-delimited packed source keys, optional receipt admission.

Reuses P1 owned memo atlas and bounded LRU. The explicit delegation to P1's
private members is version-bound and test-qualified, not a public security
boundary. All cached outputs are still primitive data from successful V1.
"""
import math, struct, hashlib
from pathlib import Path
import cache_atlas as p1
import numpy as np
import typed_geometry as v1
from cache_atlas import (CachedAtlas64,BoundedLRU,_MemoAtlas,_NO_KEY,_MISSING,
                         base_snapshot,_receipt_pack,_receipt_unpack)

_U32=struct.Struct('!I')
_F64=struct.Struct('!d')
_SPAN=struct.Struct('!II')
_COUNTS=struct.Struct('!HHHH')
def _bytes(b):
    return (_U32.pack(len(b)),b)
def _text(x):
    if type(x)is not str:raise TypeError('exact string')
    b=x.encode('utf-8')
    if not(0<len(b)<=256):raise ValueError('bounded text')
    return _bytes(b)
def _span(s,n):
    if type(s)is not v1.Span or type(s.start)is not int or type(s.end)is not int or not(0<=s.start<s.end<=n):
        raise ValueError('exact bounded span')
    return _SPAN.pack(s.start,s.end)
def _number(x):
    if type(x)is int:
        # Valid V1 numerical finite bounds cannot require unbounded digits.
        if x.bit_length()>1024:raise ValueError('bounded integer')
        b=str(x).encode('ascii')
        return (b'i',*_bytes(b))
    if type(x)is float and math.isfinite(x):return (b'f',_F64.pack(x))
    raise TypeError('exact finite number')

def packed_observation_key(o):
    try:
        if type(o)is not v1.Observation or type(o.revision)is not int or not(0<=o.revision<2**31) or type(o.raw)is not bytes:
            return _NO_KEY
        n=len(o.raw)
        if not(0<n<=v1.MAX_RAW)or not all(type(getattr(o,k))is tuple for k in ('a','b','context','path')):
            return _NO_KEY
        counts=(len(o.a),len(o.b),len(o.context),len(o.path))
        if sum(counts)>v1.MAX_FIELDS or max(counts[2:])>v1.MAX_SOURCE_SPANS:return _NO_KEY
        chunks=[b'HMCE-UKC.packed-key.v1',*_text(o.source_id),_U32.pack(o.revision),*_bytes(o.raw),
                _span(o.identity,n),_COUNTS.pack(*counts)]
        for f in o.a:
            if type(f)is not v1.AField:return _NO_KEY
            chunks.extend((*_text(f.axis),_span(f.span,n),*_number(f.low),*_number(f.high),*_text(f.unit),*_text(f.kind)))
        for f in o.b:
            if type(f)is not v1.BField or type(f.present)is not bool:return _NO_KEY
            chunks.extend((*_text(f.axis),*_text(f.label),b'1'if f.present else b'0',_span(f.span,n)))
        chunks.append(b'0'if o.role is None else b'1'+_span(o.role,n))
        chunks.extend(_span(s,n)for s in o.context)
        chunks.extend(_span(s,n)for s in o.path)
        return b''.join(chunks)
    except (TypeError,AttributeError,OverflowError,UnicodeError,ValueError,struct.error):
        return _NO_KEY

P1_PIN='a19bf5a127810e356b07b15704990fdccdfc42430ef2eecab2c3b08687326b22'

class PackedAtlas64(CachedAtlas64):
    """Same public owner API, packed exact key and optional ghost admission."""
    def __init__(self,*args,packed_mode='full',**kwargs):
        if hashlib.sha256(Path(p1.__file__).read_bytes()).hexdigest()!=P1_PIN:raise RuntimeError('P1 adjunct SHA mismatch')
        if packed_mode not in ('full','typed','second_hit'):raise ValueError('unknown packed mode')
        # P1 construction verifies pinned V1 and owner/config. Replace only
        # active tier set with an optional all-code/typed combination.
        super().__init__(*args,cache_mode='full',**kwargs)
        self.__second_hit=packed_mode=='second_hit'
        if packed_mode=='typed':
            tiers=frozenset(('code','raw','typed'))
            self._CachedAtlas64__tiers=tiers
            self._CachedAtlas64__impl._tiers=tiers
    def encode(self,obs,base_query=None,variant='adaptive'):
        self._CachedAtlas64__check()
        m=self._CachedAtlas64__impl;cache=self._CachedAtlas64__cache;tiers=self._CachedAtlas64__tiers
        k=packed_observation_key(obs)
        bk,base=base_snapshot(base_query)
        if k is _NO_KEY or bk is _NO_KEY or type(variant)is not str or variant not in v1.VARIANTS:
            return m.encode(obs,base_query,variant)
        if m._active_key is not _NO_KEY:raise RuntimeError('nested encode cache use')
        rk=(k,variant,bk);seen=False
        if 'receipt'in tiers:
            p=cache.get('receipt',rk)
            if p is not _MISSING:return _receipt_unpack(p)
            if self.__second_hit:seen=cache.get('seen',rk)is not _MISSING
        m._active_key=k
        try:
            r=m.encode(obs,base,variant)
            if 'receipt'in tiers:
                if self.__second_hit and not seen:cache.put('seen',rk,True)
                else:
                    if self.__second_hit:
                        # Remove ghost once full receipt replaces it; both
                        # counts and conservative charge remain in same bound.
                        ghost=cache.data.pop(('seen',rk),None)
                        if ghost is not None:cache.bytes_estimate-=ghost[1]
                    cache.put('receipt',rk,_receipt_pack(r))
            return r
        finally:m._active_key=_NO_KEY
