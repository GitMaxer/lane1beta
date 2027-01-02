"""Opt-in numeric memoization for fresh heterogeneous current-source reads.

This owner-local, process-local research helper holds no Frame, HKB read
lease, execution permission, learned decision, or persistent source cache.
Each successful hit replays every actual canonical dependency through a new
stock Frame read/serialization pool. SHA-256 equality is a change detector,
not source authority. As in G90 the caller serializes access to its owner.
"""
from copy import deepcopy
from dataclasses import dataclass,field,fields,is_dataclass
from hashlib import sha256
from struct import pack
from sys import getsizeof
import numpy as np
from ..hkb.body import KnowledgeBody
from ..goa_orange.cross_space import RegionSpec
from .observed_facet_bounds import FacetRequest,_bounded_name
from .observed_mixed_atlas import MixedGroup
from .observed_constraint_atlas import AnchorComparison
from .observed_ball_atlas import AnchorBall
from .current_phase_image import PhaseBasis
from .multi_scope_phase_expression import ScopedPhaseAtom
from .current_facet_scope import _CurrentFramePool
from .current_geometry_batch import (CompactMixedPlan,PhaseRankPlan,PhasePairPlan,MultiScopePhasePlan,
    _batch_preflight,_refused_batch,_execute_one,_finish_batch,CurrentGeometryBatch)

_PLAN_TYPES=(CompactMixedPlan,PhaseRankPlan,PhasePairPlan,MultiScopePhasePlan,RegionSpec,FacetRequest,
             MixedGroup,AnchorComparison,AnchorBall,ScopedPhaseAtom)


def _plan_fingerprint(namespace,max_reads,plan):
    """Strict typed exact *raw* plan identity, not a result or source hash.

    Conservatively miss upon alternate raw packet whitespace, equivalent
    numeric types/ratios or unused scope inventory changes. Physical source
    identity remains canonical in the call-local G90 pool. Unrecognized
    valid parameter representations simply disable reuse.
    """
    h=sha256(b'goa.prepared-geometry-plan.v1\0')
    def atom(tag,b):h.update(tag);h.update(pack('>Q',len(b)));h.update(b)
    def visit(x):
        t=type(x)
        if x is None:atom(b'N',b'')
        elif t is bool:atom(b'B',bytes((x,)))
        elif t is int:atom(b'I',str(x).encode())
        elif t is float:atom(b'F',pack('>d',x))
        elif t is str:atom(b'S',x.encode())
        elif t is bytes:atom(b'Y',x)
        elif t is tuple:
            atom(b'T',pack('>Q',len(x)))
            for v in x:visit(v)
        elif t is PhaseBasis:
            atom(b'P',x.digest.encode())
            for v in (x.matrix,x.bias):
                visit(tuple(v.shape));visit(v.dtype.str);visit(v.tobytes())
        elif t in _PLAN_TYPES:
            atom(b'D',t.__name__.encode())
            for f in fields(x):visit(getattr(x,f.name))
        elif isinstance(x,np.generic) and x.dtype.kind in 'biuf':
            atom(b'G',x.dtype.str.encode());atom(b'V',x.tobytes())
        else:raise TypeError('no exact reusable plan encoding')
    try:visit(namespace);visit(max_reads);visit(plan)
    except (TypeError,ValueError,OverflowError):return None
    return h.hexdigest()


def _footprint(x,seen):
    """Conservative owned-object size proxy, not process RSS."""
    i=id(x)
    if i in seen:return 0
    seen.add(i);size=getsizeof(x)
    if type(x) in (tuple,list):return size+sum(_footprint(v,seen)for v in x)
    if type(x) is dict:return size+sum(_footprint(k,seen)+_footprint(v,seen)for k,v in x.items())
    if isinstance(x,np.ndarray):return size+x.nbytes # may count owned bytes twice, safe cap
    if is_dataclass(x):return size+getsizeof(vars(x))+sum(_footprint(getattr(x,f.name),seen)for f in fields(x))
    if x is None or type(x) in (bool,int,float,str,bytes) or isinstance(x,np.generic):return size
    raise TypeError('unexpected reusable numeric result value')


@dataclass(frozen=True)
class _Memo:
    deps:tuple # ordered unique canonical packet SHA and exact current frame SHA
    entry:tuple # numeric result, batch-row binding, logical calls and bytes
    size:int


@dataclass(frozen=True)
class PreparedBatchResult:
    batch:CurrentGeometryBatch
    numeric_hits:int
    numeric_computations:int
    cached_plans:int
    cached_bytes_proxy:int
    execution_permitted:bool=field(default=False,init=False)


class PreparedGeometryBatch:
    """Explicit in-memory opt-in memo. Same owner only; close discards all state.

    No external cache import. Only previous successful call's bounded plan
    entries are retained. The result is a detached copy, not a shared mutable
    cache object. This is ordinary Python API encapsulation, not a sandbox.
    """
    def __init__(self,body,namespace,*,max_bytes=16<<20):
        if type(body)is not KnowledgeBody:raise ValueError('explicit current owner')
        _bounded_name(namespace)
        if body._owner.namespace!=namespace:raise ValueError('foreign namespace')
        if type(max_bytes)is not int or not 0<=max_bytes<=64<<20:raise ValueError('bounded numeric memo storage')
        self._body=body;self._owner=body._owner;self._namespace=namespace;self._max_bytes=max_bytes
        self._memo={};self._active=True;self._busy=False

    def close(self):
        if self._busy:raise ValueError('active prepared geometry call')
        self._active=False;self._memo.clear();self._body=None;self._owner=None

    def execute(self,body,*,namespace,plans,max_reads=4096):
        if not self._active or self._busy or body is not self._body or body._owner is not self._owner or namespace!=self._namespace:
            raise ValueError('foreign, closed or active prepared geometry owner')
        self._busy=True
        try:return self._execute(body,namespace,plans,max_reads)
        finally:self._busy=False

    def _execute(self,body,namespace,plans,max_reads):
        journal_size=len(body._journal)
        status,args,packets,extended=_batch_preflight(body,namespace,plans,max_reads)
        if body._owner is not self._owner or len(body._journal)!=journal_size:
            raise ValueError("current source changed during prepared preflight")
        if status!='ready':return PreparedBatchResult(_refused_batch(status),0,0,len(self._memo),sum(m.size for m in self._memo.values()))
        fingerprints=tuple(_plan_fingerprint(namespace,max_reads,p)for p in plans)
        if body._owner is not self._owner or len(body._journal)!=journal_size:
            raise ValueError("current source changed during prepared plan binding")
        by_digest={sha256(packet).hexdigest():packet for packet in packets}
        if len(by_digest)!=len(packets):raise ValueError("canonical packet digest collision")
        pool=_CurrentFramePool(body,namespace,packets)
        staged={};cached_size=hits=computations=0;entries=[]
        try:
            for key,entry in zip(fingerprints,args):
                memo=self._memo.get(key) if key is not None else None
                prefix=[];hit=False
                if memo is not None:
                    # Stop at FIRST changed dependency. Prior identical frames
                    # imply identical deterministic control flow up to here.
                    # If implementation ever violates that invariant, below
                    # check refuses instead of returning a false G90 binding.
                    hit=True
                    for packet_sha,digest in memo.deps:
                        if packet_sha not in by_digest:raise ValueError('unqualified memo packet')
                        packet=by_digest[packet_sha];prefix.append(packet)
                        if pool.get(packet)[1]!=digest:hit=False;break
                if hit:
                    value=deepcopy(memo.entry);deps=memo.deps;hits+=1
                else:
                    pool.start_plan_trace()
                    value=_execute_one(body,namespace,entry,pool)
                    trace=pool.finish_plan_trace();computations+=1
                    if tuple(p for p,_ in trace[:len(prefix)])!=tuple(prefix):
                        raise ValueError('prepared dependency order changed before first differing frame')
                    deps=tuple((sha256(packet).hexdigest(),digest)for packet,digest in trace)
                entries.append(value)
                if key is None or key in staged:continue
                if hit:m=memo
                else:
                    try:size=_footprint((key,deps,value),set())+getsizeof(_Memo)
                    except TypeError:continue # no reuse of unrecognized result layout
                    if size>self._max_bytes-cached_size:continue
                    m=_Memo(deps,deepcopy(value),size)
                if m.size<=self._max_bytes-cached_size:staged[key]=m;cached_size+=m.size
            # Recheck mutable caller plan representations and source epoch.
            if fingerprints!=tuple(_plan_fingerprint(namespace,max_reads,p)for p in plans):
                raise ValueError('prepared plan changed during batch')
            batch=_finish_batch(namespace,extended,pool,tuple(entries))
            pool.guard()
            self._memo=staged
            return PreparedBatchResult(batch,hits,computations,len(staged),cached_size)
        finally:pool.close()
