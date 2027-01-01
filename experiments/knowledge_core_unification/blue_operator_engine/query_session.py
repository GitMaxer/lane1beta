"""Experimental exact per-query resonance session.

Caches only unweighted prepared page responses and optional geometric DAG
intermediates under explicit owner/query/frame/model generation pins.
No read/evidence authority, no native clock skipping, no model mutation.
"""
from __future__ import annotations
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass,fields,is_dataclass
from hashlib import sha256
from types import MappingProxyType
import struct,sys
import numpy as np
from .engine import KnowledgeFrame,Cost,digest,unitary_step,chart_step,chart_compile_key
from .prepared import PreparedResonator
from .tensor_sketch import _frozen


class StaleSession(RuntimeError):pass


def _fingerprint(value):
    """Deterministic typed content digest once per registered generation."""
    h=sha256()
    def put(tag,data=b''):
        h.update(tag);h.update(struct.pack('>Q',len(data)));h.update(data)
    def visit(x):
        if x is None:put(b'n')
        elif isinstance(x,(bool,np.bool_)):put(b'b',b'1' if x else b'0')
        elif isinstance(x,(int,np.integer)):put(b'i',str(int(x)).encode())
        elif isinstance(x,(float,np.floating)):put(b'f',struct.pack('>d',float(x)))
        elif isinstance(x,str):put(b's',x.encode())
        elif isinstance(x,bytes):put(b'y',x)
        elif isinstance(x,np.ndarray):
            if x.flags.writeable:raise ValueError('mutable registered numeric model array')
            put(b'a',repr((x.dtype.str,x.shape)).encode());put(b'v',np.ascontiguousarray(x).tobytes())
        elif isinstance(x,Mapping):
            put(b'm',str(len(x)).encode())
            for k in sorted(x,key=repr):visit(k);visit(x[k])
        elif isinstance(x,(tuple,list,frozenset,set)):
            seq=tuple(sorted(x,key=repr)) if isinstance(x,(set,frozenset)) else tuple(x)
            put(b'q',str(len(seq)).encode())
            for v in seq:visit(v)
        elif is_dataclass(x):
            put(b'c',(type(x).__module__+'.'+type(x).__qualname__).encode())
            names={f.name for f in fields(x)}
            for f in fields(x):visit(f.name);visit(getattr(x,f.name))
            # Derived compiled arrays and LocalUnitary batches may be
            # effective execution state despite not being declared fields.
            for k,v in sorted(getattr(x,'__dict__',{}).items()):
                if k not in names:visit(k);visit(v)
        else:raise ValueError('unsupported registered model fingerprint type: '+type(x).__name__)
    visit(value);return h.hexdigest()


@dataclass(frozen=True,init=False,slots=True)
class PreparedGeneration:
    """Immutable plan snapshot and exact source-structure pin.

    Source PreparedResonator is not itself frozen; bind all its fields and
    check reference/key identity cheaply on reads. Numeric arrays in bank,
    pages and compiled plans are immutable contracts; content hashed once.
    """
    serial:int
    content_digest:str
    _source:PreparedResonator
    bank:object
    pages:tuple
    names:tuple
    widths:tuple
    nodes:tuple
    outputs:tuple
    requirements:tuple
    d:int
    compiled:MappingProxyType
    chart_compiled:MappingProxyType
    _compiled_source:object
    _chart_source:object

    def __init__(self,prep,serial):
        if not isinstance(prep,PreparedResonator) or type(serial)!=int or serial<0:
            raise ValueError('prepared reader and nonnegative generation serial required')
        vals=dict(serial=serial,_source=prep,bank=prep._bank,pages=prep._pages,names=prep._names,
            widths=prep._widths,nodes=prep._nodes,outputs=prep._outputs,requirements=prep._requirements,d=prep._d,
            compiled=MappingProxyType(dict(prep._compiled)),chart_compiled=MappingProxyType(dict(prep._chart_compiled)),
            _compiled_source=prep._compiled,_chart_source=prep._chart_compiled)
        pin=_fingerprint((vals['bank'],vals['pages'],vals['names'],vals['widths'],vals['nodes'],
            vals['outputs'],vals['requirements'],vals['d'],vals['compiled'],vals['chart_compiled']))
        vals['content_digest']=pin
        for k,v in vals.items():object.__setattr__(self,k,v)

    def structure_current(self):
        p=self._source
        try:
            if not (p._bank is self.bank and p._pages is self.pages and p._names is self.names
                    and p._widths is self.widths and p._nodes is self.nodes and p._outputs is self.outputs
                    and p._requirements is self.requirements and p._d==self.d
                    and p._compiled is self._compiled_source and p._chart_compiled is self._chart_source):
                return False
            return (len(p._compiled)==len(self.compiled) and all(p._compiled.get(k) is v for k,v in self.compiled.items())
                and len(p._chart_compiled)==len(self.chart_compiled) and all(p._chart_compiled.get(k) is v for k,v in self.chart_compiled.items()))
        except (AttributeError,TypeError):
            return False


class PreparedModelHandle:
    """Explicit model-generation authority for this detached reader only."""
    def __init__(self,prepared,serial=0):
        self._active=PreparedGeneration(prepared,serial)
    @property
    def generation(self):return self._active
    def revise(self,prepared,serial):
        if type(serial)!=int or serial<=self._active.serial:raise ValueError('strictly increasing model generation required')
        self._active=PreparedGeneration(prepared,serial)
        return self._active


@dataclass(frozen=True)
class SessionRead:
    frame_identity:str
    model_generation:int
    model_digest:str
    tick:int
    values:np.ndarray
    selected:tuple[int,...]
    costs:Cost
    evaluated_nodes:tuple[int,...]
    reused_nodes:tuple[int,...]
    evaluated_pages:tuple[int,...]
    reused_pages:tuple[int,...]
    node_digests:tuple[tuple[int,str],...]
    cached_payload_bytes:int
    cache_entries:int
    evictions:int
    local_new_payload_bytes:int
    cache_metadata_bytes_lower_bound:int


def _query(value):
    if isinstance(value,str):v=value.encode('utf8')
    elif isinstance(value,bytes):v=value
    else:raise ValueError('exact query bytes or text required')
    if not v or len(v)>65536:raise ValueError('bounded nonempty query required')
    return v


class PreparedSession:
    """One bounded query+owner-generation session.

    owner_generation is an opaque identity token from the caller's known
    physical owner/snapshot lifecycle; replace it on rollback, unknown
    generation or source authority change. This cache cannot independently
    certify HKB Atlas freshness. By default consecutive physical read ticks
    are required; nonconsecutive mode needs explicit known-generation
    guarantee from caller.
    """
    def __init__(self,model,owner,owner_generation,query,frame,start_tick,*,max_payload_bytes=4096,
                 cache_nodes=True,require_consecutive=True):
        if (not isinstance(model,PreparedModelHandle) or owner is None or owner_generation is None
            or not isinstance(frame,KnowledgeFrame) or type(start_tick)!=int or start_tick<0
            or type(max_payload_bytes)!=int or max_payload_bytes<0
            or type(cache_nodes)!=bool or type(require_consecutive)!=bool):
            raise ValueError('valid owner/generation/frame/tick/cache contract required')
        gen=model.generation
        if (frame.names,frame.widths)!=(gen.names,gen.widths) or not gen.structure_current():
            raise StaleSession('initial model/frame signature mismatch')
        self._model=model;self._gen=gen;self._owner=owner;self._owner_generation=owner_generation
        self._query=_query(query);self._frame_identity=frame.identity
        self._start_tick=start_tick;self._last_tick=None;self._cap=max_payload_bytes
        self._cache_nodes=cache_nodes;self._consecutive=require_consecutive
        self._cache=OrderedDict();self._payload=0;self._entry_metadata=0;self._closed=False;self._reason=None
    @property
    def cached_payload_bytes(self):return self._payload
    @property
    def closed(self):return self._closed
    @property
    def generation(self):return self._gen
    def close(self,reason='closed'):
        self._cache.clear();self._payload=0;self._entry_metadata=0;self._closed=True;self._reason=reason
    def _stale(self,reason):
        self.close(reason);raise StaleSession(reason)
    def _validate_pin(self,owner,owner_generation,query,frame,tick,generation):
        if self._closed:raise StaleSession(self._reason)
        if owner is not self._owner or owner_generation is not self._owner_generation:
            self._stale('owner/physical generation changed')
        if generation is not self._gen or self._model.generation is not self._gen or not self._gen.structure_current():
            self._stale('model generation/structure changed')
        try:q=_query(query)
        except ValueError:self._stale('invalid query identity')
        if not isinstance(frame,KnowledgeFrame) or q!=self._query or frame.identity!=self._frame_identity:
            self._stale('query/source frame changed')
        if type(tick)!=int or tick<0:
            self._stale('invalid known physical tick')
        if self._last_tick is None:
            if tick!=self._start_tick:self._stale('not declared initial tick')
        elif tick<=self._last_tick or (self._consecutive and tick!=self._last_tick+1):
            self._stale('nonmonotonic or unknown-gap physical tick')
    def _get(self,key):
        if key not in self._cache:return None
        v=self._cache.pop(key);self._cache[key]=v;return v
    def _put(self,key,v):
        # Stored payload always immutable; local scratch remains separate.
        a=_frozen(v,np.float64)
        if a.nbytes>self._cap:return a,0
        if key in self._cache:
            old=self._cache.pop(key);self._payload-=old.nbytes;self._entry_metadata-=sys.getsizeof(key)+sys.getsizeof(old)
        evictions=0
        while self._payload+a.nbytes>self._cap:
            oldkey,old=self._cache.popitem(last=False);self._payload-=old.nbytes;self._entry_metadata-=sys.getsizeof(oldkey)+sys.getsizeof(old);evictions+=1
        self._cache[key]=a;self._payload+=a.nbytes;self._entry_metadata+=sys.getsizeof(key)+sys.getsizeof(a)
        return a,evictions

    def read(self,owner,owner_generation,query,frame,g,tick,generation,*,trace=False):
        self._validate_pin(owner,owner_generation,query,frame,tick,generation)
        gen=self._gen
        g=np.asarray(g,dtype=np.float64)
        if g.shape!=(len(gen.pages),) or not np.isfinite(g).all() or np.any(g<0) or not np.isclose(g.sum(),1,atol=1e-12):
            raise ValueError('valid independent normalized gate required')
        selected=tuple(int(i) for i in np.flatnonzero(g))
        ns=len(gen.names);local={};source_fields=None
        cost=Cost();evaluated_nodes=[];reused_nodes=[];eval_pages=[];reused_pages=[];digests=[]
        evictions=0;local_new=0;cache_hits=0
        def node(i):
            nonlocal cost,evictions,local_new,source_fields,cache_hits
            if i<ns:
                if source_fields is None:source_fields=tuple(frame.fields().values())
                return source_fields[i]
            if i in local:return local[i]
            key=('node',i)
            old=self._get(key) if self._cache_nodes else None
            if old is not None:
                local[i]=old;reused_nodes.append(i);cache_hits+=1
                if trace:digests.append((i,digest(old)))
                return old
            kind,name,backend,order,parents=gen.nodes[i-ns]
            args=tuple(node(j) for j in parents)
            if kind=='phase':
                op=gen.compiled[name];x=op.apply_real(args[0]);c=Cost(phase_channels=op.operator.width)
            elif kind=='join':
                x=np.concatenate(args);c=Cost(join_terms=len(x))
            elif kind=='chart':
                path,inverse=order
                x,c=chart_step(gen.bank.charts[name],args[0],path,inverse,backend,gen.chart_compiled.get(chart_compile_key(name,path,backend)))
            elif kind=='unitary':
                x,c=unitary_step(gen.bank.unitaries[name],args[0])
            elif kind=='multi':
                op=gen.bank.multi[name];r=op.receipt(args,backend,order);x=r.value
                c=Cost(hash_terms=sum(r.input_nnz),products=sum(v or 0 for v in r.stage_products),
                    fft_bins=sum(m=='fft' for m in r.modes)*(op.width//2+1),
                    fold_additions=sum(m=='dense' for m in r.modes)*(op.width-1),
                    source_sign_terms=sum(len(v) for v in args) if backend=='outer' else sum(r.input_nnz),
                    pair_address_terms=sum((p or 0) for p,m in zip(r.stage_products,r.modes) if m in ('event','outer')))
            elif backend=='direct' and not trace:
                op=gen.bank.sketches[name];a,b=args;na,nb=int(np.count_nonzero(a)),int(np.count_nonzero(b))
                x=op.bind_fast(a,b,'direct');c=Cost(hash_terms=na+nb,products=na*nb,
                    source_sign_terms=na+nb,pair_address_terms=na*nb,support_scan_terms=len(a)+len(b))
            else:
                r=gen.bank.sketches[name].receipt(args[0],args[1],backend);x=r.value
                c=Cost(hash_terms=r.hash_terms,products=r.products or 0,fft_bins=r.fft_bins,fold_additions=r.fold_additions,
                    source_sign_terms=r.source_sign_terms,pair_address_terms=r.pair_address_terms,
                    diagnostic_count_terms=r.diagnostic_count_terms)
            cost=cost+c;local_new+=x.nbytes;evaluated_nodes.append(i)
            if self._cache_nodes:
                x,e=self._put(key,x);evictions+=e
            local[i]=x
            if trace:digests.append((i,digest(x)))
            return x
        try:
            y=np.zeros((len(gen.pages),gen.d))
            for i in selected:
                key=('page',i);v=self._get(key)
                if v is not None:
                    reused_pages.append(i);cache_hits+=1
                else:
                    page=gen.pages[i];feature=page.feature(node(gen.outputs[i]))
                    # Never divide a previously weighted output by g:
                    # retain exactly the same unweighted dot product as
                    # PreparedResonator performs before g multiplication.
                    v=feature@page.memory
                    if not np.isfinite(v).all():raise FloatingPointError('nonfinite unweighted page response')
                    local_new+=v.nbytes;v,e=self._put(key,v);evictions+=e
                    eval_pages.append(i)
                    cost=cost+page.preprocessing_cost+Cost(memory_macs=page.memory.size)
                y[i]=v*g[i]
            cost=cost+Cost(cached_steps=cache_hits,weight_muls=gen.d*len(selected))
            if not np.isfinite(y).all():raise FloatingPointError('nonfinite prepared session resonance')
            # Recheck source/model pin after compute; a concurrent revision
            # invalidates cache/results even if the operation completed.
            if (self._model.generation is not gen or not gen.structure_current() or frame.identity!=self._frame_identity):
                self._stale('source/model changed during read')
            self._last_tick=tick
            metadata=sys.getsizeof(self._cache)+self._entry_metadata
            return SessionRead(self._frame_identity,gen.serial,gen.content_digest,tick,_frozen(y,np.float64),selected,cost,
                tuple(evaluated_nodes),tuple(reused_nodes),tuple(eval_pages),tuple(reused_pages),tuple(digests),
                self._payload,len(self._cache),evictions,local_new,max(0,int(metadata)))
        except BaseException:
            if not self._closed:self.close('failed read')
            raise
