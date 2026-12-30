"""Optional byte-exact memoization for pinned Blue HMCE V1 (CPU-only).

Single-owner, process-local/thread-local adjunct. No V1 source edits or
global monkeypatch. The wrapper owns a private model; its only public mutation
methods invalidate all cache tiers even if the operation fails or is a no-op.
As in V1 this is a research contract, not a Python security sandbox.
"""
from __future__ import annotations
from collections import OrderedDict, Counter
from pathlib import Path
import dataclasses, hashlib, math, os, struct, sys, threading, types
import numpy as np
import typed_geometry as v1

PIN='ca2a99f66847c1429af6506b7c6c28c50e24b8e0f727b00e4cf5134997548e3c'
MODES={'code':frozenset(('code',)),
       'typed':frozenset(('raw','typed')),
       'full':frozenset(('code','raw','typed','receipt'))}
_NO_KEY=object()
_MISSING=object()

def _span(s):
    if type(s)is not v1.Span or type(s.start)is not int or type(s.end)is not int:
        raise TypeError('unsupported span key')
    return (s.start,s.end)

def _number(x):
    # JSON receipts and semantic code distinguish int/float including signed zero.
    if type(x)is int:return ('i',x)
    if type(x)is float and math.isfinite(x):return ('f',struct.pack('!d',x))
    raise TypeError('unsupported exact number key')

def _str(x):
    if type(x)is not str:raise TypeError('unsupported string key')
    return x

def observation_key(o):
    """Exact immutable primitive key, not hash digest; malformed -> no cache.

    Range/schema/span checks remain V1's responsibility on first successful
    evaluation. A malformed record cannot match a valid key via Python numeric
    coercion or custom equality. No calls to user-defined hash/equality.
    """
    try:
        if type(o)is not v1.Observation or type(o.revision)is not int or type(o.raw)is not bytes:
            return _NO_KEY
        if not (0<len(o.raw)<=v1.MAX_RAW) or not all(type(getattr(o,k))is tuple for k in ('a','b','context','path')):
            return _NO_KEY
        if len(o.a)+len(o.b)+len(o.context)+len(o.path)>v1.MAX_FIELDS:
            return _NO_KEY
        af=[];bf=[]
        for f in o.a:
            if type(f)is not v1.AField:return _NO_KEY
            af.append((_str(f.axis),_span(f.span),_number(f.low),_number(f.high),_str(f.unit),_str(f.kind)))
        for f in o.b:
            if type(f)is not v1.BField or type(f.present)is not bool:return _NO_KEY
            bf.append((_str(f.axis),_str(f.label),f.present,_span(f.span)))
        return (_str(o.source_id),o.revision,o.raw,_span(o.identity),tuple(af),tuple(bf),
                None if o.role is None else _span(o.role),tuple(_span(x)for x in o.context),
                tuple(_span(x)for x in o.path))
    except (TypeError,AttributeError,OverflowError):
        return _NO_KEY

def base_snapshot(q):
    if q is None:return (None,None)
    # Strictly exact ndarray inputs are safely snapshotted. Others (array
    # subclasses/coercible custom objects) use original V1 semantics un-cached.
    if type(q)is not np.ndarray or q.shape!=(v1.NATIVE_DIM,) or q.dtype!=np.dtype('float32'):
        return (_NO_KEY,q)
    b=q.tobytes(order='C')
    x=np.frombuffer(b,dtype=np.float32)
    if not np.isfinite(x).all():return (_NO_KEY,q)
    return (b,x)

def deep_size(x, seen=None):
    """Approximate recursively reachable Python/NumPy retained bytes, de-aliased.

    Counts only explicit containers, dataclass instances, ndarray buffers,
    scalars, and instance __dict__; intentionally excludes class/function
    globals, code objects, library/malloc arenas and transient workspace.
    ndarray getsizeof includes owned buffer, otherwise count actual base.
    """
    if seen is None:seen=set()
    if id(x)in seen:return 0
    seen.add(id(x))
    n=sys.getsizeof(x)
    if isinstance(x,np.ndarray):
        return n+(deep_size(x.base,seen) if x.base is not None else 0)
    if isinstance(x,dict):return n+sum(deep_size(k,seen)+deep_size(v,seen)for k,v in x.items())
    if isinstance(x,(tuple,list,set,frozenset)):return n+sum(deep_size(y,seen)for y in x)
    if dataclasses.is_dataclass(x) and not isinstance(x,type):
        return n+deep_size(vars(x),seen)
    return n

class BoundedLRU:
    """Single cache budget across all tiers, deterministic oldest eviction."""
    def __init__(self,max_entries,max_bytes):
        if type(max_entries)is not int or type(max_bytes)is not int or not(1<=max_entries<=65536 and 1024<=max_bytes<=256*1024**2):
            raise ValueError('bounded cache capacities required')
        self.max_entries=max_entries;self.max_bytes=max_bytes;self.data=OrderedDict()
        self.bytes_estimate=0;self.tally=Counter()
    def get(self,tier,key):
        x=(tier,key);v=self.data.get(x,_MISSING)
        self.tally[tier+('_miss'if v is _MISSING else'_hit')]+=1
        if v is not _MISSING:self.data.move_to_end(x)
        return _MISSING if v is _MISSING else v[0]
    def put(self,tier,key,value):
        x=(tier,key)
        # Conservative per-entry charge includes the primitive key and value
        # plus allowance for dictionary node/tuple overhead. Shared objects
        # across entries are double-counted deliberately.
        cost=deep_size((x,value))+256
        if cost>self.max_bytes:
            self.tally[tier+'_oversize']+=1;return
        old=self.data.pop(x,None)
        if old is not None:self.bytes_estimate-=old[1]
        while self.data and (len(self.data)>=self.max_entries or self.bytes_estimate+cost>self.max_bytes):
            oldk,oldv=self.data.popitem(last=False)
            self.bytes_estimate-=oldv[1];self.tally[oldk[0]+'_evicted']+=1
        self.data[x]=(value,cost);self.bytes_estimate+=cost
        assert len(self.data)<=self.max_entries and self.bytes_estimate<=self.max_bytes
    def clear(self):
        self.data.clear();self.bytes_estimate=0;self.tally['invalidations']+=1
    def stats(self):
        cnt=Counter(k[0]for k in self.data)
        charges=Counter()
        for k,(_,cost)in self.data.items():charges[k[0]]+=cost
        return dict(entries=len(self.data),max_entries=self.max_entries,max_bytes=self.max_bytes,
                    charged_bytes=self.bytes_estimate,accounted_reachable_bytes=deep_size(self.data),
                    entries_by_tier=dict(cnt),charged_bytes_by_tier=dict(charges),tally=dict(self.tally))

def _block_pack(b):
    return tuple(getattr(b,f.name)for f in dataclasses.fields(v1.BlockReceipt))
def _blocks_unpack(b):
    return tuple(v1.BlockReceipt(*x)for x in b)
def _receipt_pack(r):
    # Store immutable primitives, not the public frozen dataclass instance;
    # caller object.__setattr__ cannot corrupt future cached receipts.
    return (r.source_sha,r.identity_sha,r.identity_known,r.variant,r.status,
            r.typed_bytes,r.vector_bytes,tuple(map(_block_pack,r.blocks)),
            r.angle,r.norm,r.digest,r.model_sha,r.property_states)
def _receipt_unpack(p):
    return v1.GeometryReceipt(*p[:7],_blocks_unpack(p[7]),*p[8:])
def _raw_pack(raw):
    i,v,c,s=raw
    return (i,tuple(v[k].tobytes()for k in v1.BLOCKS),tuple(c[k]for k in v1.BLOCKS),s)
def _raw_unpack(p):
    i,b,c,s=p
    return i,{k:np.frombuffer(b[j],dtype=np.float64).copy()for j,k in enumerate(v1.BLOCKS)},dict(zip(v1.BLOCKS,c)),s
def _typed_pack(typed):
    i,v,b,s=typed
    return (i,v.tobytes(),tuple(map(_block_pack,b)),s)
def _typed_unpack(p):
    return p[0],np.frombuffer(p[1],dtype=np.float64).copy(),_blocks_unpack(p[2]),p[3]

class _MemoAtlas(v1.TypedAtlas64):
    def __init__(self,*args,cache,tiers,**kwargs):
        super().__init__(*args,**kwargs)
        self._memo=cache;self._tiers=tiers;self._active_key=_NO_KEY
        # Private function object uses exact original bytecode/globals except
        # the pure code symbol. Never monkeypatch module state or donor.
        orig=v1.TypedAtlas64._raw_blocks
        g=dict(orig.__globals__);g['code']=self._code
        self._raw_with_code=types.FunctionType(orig.__code__,g,orig.__name__,orig.__defaults__,orig.__closure__)
    def _code(self,seed,domain,payload,width):
        # The donor's canonical preimage is an exact deterministic key.
        key=v1.canon(['HMCE-UKC.geometry.v1',int(seed),domain,payload,width])
        p=self._memo.get('code',key)
        if p is _MISSING:
            p=v1.code(seed,domain,payload,width).tobytes();self._memo.put('code',key,p)
        # Read-only immutable buffer, consumed internally by pinned V1.
        return np.frombuffer(p,dtype=np.float64)
    def _raw_blocks(self,obs):
        k=self._active_key
        if k is _NO_KEY:return super()._raw_blocks(obs)
        if 'raw'in self._tiers:
            p=self._memo.get('raw',k)
            if p is not _MISSING:return _raw_unpack(p)
        r=self._raw_with_code(self,obs)if'code'in self._tiers else super()._raw_blocks(obs)
        if 'raw'in self._tiers:self._memo.put('raw',k,_raw_pack(r))
        return r
    def _typed(self,obs,variant):
        k=self._active_key
        if k is _NO_KEY or 'typed'not in self._tiers:return super()._typed(obs,variant)
        tk=(k,variant);p=self._memo.get('typed',tk)
        if p is not _MISSING:return _typed_unpack(p)
        r=super()._typed(obs,variant);self._memo.put('typed',tk,_typed_pack(r));return r

class CachedAtlas64:
    """Drop-in public V1 research API for one owned model.

    Model config is constructed once, private, immutable by ordinary public
    interface. Only .observe/.revoke/.fit are mutators; all clear caches in
    finally, including partial failure. Access to private internals or use of
    object.__setattr__ on private model state is outside the contract.
    """
    def __init__(self,*args,cache_mode='full',max_entries=8192,max_bytes=32*1024**2,**kwargs):
        if hashlib.sha256(Path(v1.__file__).read_bytes()).hexdigest()!=PIN:
            raise RuntimeError('frozen donor V1 SHA mismatch')
        if cache_mode not in MODES:raise ValueError('unknown cache mode')
        self.__cache=BoundedLRU(max_entries,max_bytes)
        self.__impl=_MemoAtlas(*args,cache=self.__cache,tiers=MODES[cache_mode],**kwargs)
        self.__owner=(os.getpid(),threading.get_ident());self.__tiers=MODES[cache_mode]
    def __check(self):
        if (os.getpid(),threading.get_ident())!=self.__owner:
            raise RuntimeError('cache owner process/thread mismatch')
    @property
    def layout(self):
        self.__check();return v1.Layout(**vars(self.__impl.layout))
    @property
    def seed(self):
        self.__check();return self.__impl.seed
    def observe(self,obs,split='fit'):
        self.__check()
        try:return self.__impl.observe(obs,split)
        finally:self.__cache.clear()
    def revoke(self,source_id,expected_revision):
        self.__check()
        try:return self.__impl.revoke(source_id,expected_revision)
        finally:self.__cache.clear()
    def fit(self):
        self.__check()
        try:return self.__impl.fit()
        finally:self.__cache.clear()
    def summary(self):
        self.__check();return self.__impl.summary()
    def bridge_snapshot(self):
        self.__check();return self.__impl.bridge_snapshot()
    def verify_bridge_snapshot(self,snapshot):
        self.__check();return self.__impl.verify_bridge_snapshot(snapshot)
    def cache_stats(self):
        self.__check();return self.__cache.stats()
    def clear_cache(self):
        self.__check();self.__cache.clear()
    def encode(self,obs,base_query=None,variant='adaptive'):
        self.__check()
        k=observation_key(obs)
        bk,base=base_snapshot(base_query)
        if k is _NO_KEY or bk is _NO_KEY or type(variant)is not str or variant not in v1.VARIANTS:
            return self.__impl.encode(obs,base_query,variant)
        if self.__impl._active_key is not _NO_KEY:raise RuntimeError('nested encode cache use')
        rk=(k,variant,bk)
        if 'receipt'in self.__tiers:
            p=self.__cache.get('receipt',rk)
            if p is not _MISSING:return _receipt_unpack(p)
        self.__impl._active_key=k
        try:
            r=self.__impl.encode(obs,base,variant)
            # Even a successful encode is cached as primitive data only.
            if 'receipt'in self.__tiers:self.__cache.put('receipt',rk,_receipt_pack(r))
            return r
        finally:self.__impl._active_key=_NO_KEY
    def allocation_audit(self):
        self.__check();return allocation_audit(self.__impl,self.__cache)

def allocation_audit(model,cache=None):
    """Exact matrix/source payload counts and explicit reachable-size estimates.

    All activated comparator matrices are retained at once by V1, not just
    the current sparse candidate. Counts exclude transient fit arrays and
    process overhead. Python estimate de-duplicates references across retained
    containers. Serialized snapshot size is separate (not retained).
    """
    matrices={}
    for mode,ds in model._models.items():
        arrays=[a for items in ds.values()for _,W,_ in items for a in ((W,)if isinstance(W,np.ndarray)else W)]
        matrices[mode]=dict(arrays=len(arrays),elements=sum(a.size for a in arrays),payload_bytes=sum(a.nbytes for a in arrays),
                            dtype=sorted(set(str(a.dtype)for a in arrays)))
    rows=[r for _,_,_,rr in model._sources.values()for r in rr.values()]
    unique_raw={id(r.obs.raw):r.obs.raw for r in rows}
    ledger=dict(sources=len(model._sources),rows=len(rows),history=len(model._history),
                tombstones=len(model._tombstone),raw_unique_payload_bytes=sum(map(len,unique_raw.values())),
                row_vector_payload_bytes=sum(v.nbytes for r in rows for v in r.vectors.values()),
                reachable_bytes=deep_size((model._sources,model._history,model._tombstone,model._schemas,model._known)))
    matrices_bytes=sum(x['payload_bytes']for x in matrices.values())
    maps_reachable=deep_size((model._models,model._bridges,model._sham_perm,model._sham_sign))
    retained_model=deep_size((model._sources,model._history,model._tombstone,model._schemas,model._known,
                             model._models,model._bridges,model._sham_perm,model._sham_sign,model._slices,model.layout))
    snapshot_bytes=len(v1.canon(model.bridge_snapshot())) if model._fit_epoch==model._epoch else None
    return dict(matrix_modes=matrices,all_matrix_payload_bytes=matrices_bytes,ledger=ledger,
                maps_metadata_reachable_bytes=maps_reachable,model_reachable_subset_bytes=retained_model,
                snapshot_json_bytes=snapshot_bytes,vector_bytes=64*4,
                cache=None if cache is None else cache.stats(),
                accounting='explicit retained subset; not RSS, energy, or physical ticks')
