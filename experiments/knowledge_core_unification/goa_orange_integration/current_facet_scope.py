"""Private call-local typed facet source scope, no persistent receipt lease."""
from hashlib import sha256
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query
from ..goa_orange.cross_space import RegionSpec,Receipt
from .observed_facet_bounds import FacetRequest,_bounded_name
from .role_refinement import _field

class _CurrentFramePool:
    """Private, one serialized batch of actual source reads, no lease."""
    def __init__(self,body,namespace,packets):
        self.body=body;self.namespace=namespace;self.allowed=frozenset(packets)
        self.frames={};self.active=True;self.source_calls=0;self.source_bytes=0;self.source_inspected=0;self.serializations=0
        self._owner=body._owner;self._journal_size=len(body._journal);self._trace=None
    def qualify(self,body,namespace,packets):
        if not self.active or self.body is not body or self.namespace!=namespace or not set(packets)<=self.allowed:raise ValueError('foreign or closed current frame pool')
    def guard(self):
        if not self.active or self.body._owner is not self._owner or len(self.body._journal)!=self._journal_size:raise ValueError('current source changed during batch')
    def get(self,p):
        self.guard()
        if not self.active or p not in self.allowed:raise ValueError('unqualified pooled source packet')
        if p not in self.frames:
            frame=self.body.read(p);self.guard();wire=frame.wire();self.guard()
            self.frames[p]=(frame,sha256(wire).hexdigest(),len(wire))
            self.source_calls+=1;self.serializations+=1;self.source_bytes+=len(p)+len(wire);self.source_inspected+=frame.inspected
        if self._trace is not None:self._trace[p]=self.frames[p][1]
        return self.frames[p]
    def start_plan_trace(self):
        self.guard()
        if self._trace is not None:raise ValueError("active current plan trace")
        self._trace={}
    def finish_plan_trace(self):
        self.guard()
        if self._trace is None:raise ValueError("missing current plan trace")
        deps=tuple(self._trace.items());self._trace=None;return deps
    def close(self):
        self.active=False;self.frames.clear();self._trace=None

class _CurrentFacetScope:
    def __init__(self,body,namespace,spec,refs,candidates,max_reads,_pool=None):
        if type(body)is not KnowledgeBody or type(spec)is not RegionSpec:raise ValueError('explicit current local chart/owner')
        _bounded_name(namespace)
        if type(refs)is not tuple or len(refs)>128 or type(candidates)is not tuple or not 1<=len(candidates)<=256:raise ValueError('bounded explicit source inventory')
        all_refs=(*refs,*candidates)
        if any(type(r)is not FacetRequest or type(r.packet)is not bytes for r in all_refs):raise ValueError('typed current anchor request')
        for r in all_refs:_bounded_name(r.anchor);_bounded_name(r.identity)
        if len({r.anchor for r in candidates})!=len(candidates):raise ValueError('unique candidate anchors')
        if type(max_reads)is not int or not 1<=max_reads<=4096:raise ValueError('bounded source read cap')
        if sum(len(r.packet)for r in all_refs)>16<<20 or sum(len(p)for p in spec.packets)>16<<20:raise ValueError('aggregate explicit packet cap')
        scope={Query.parse(p).wire()for p in spec.packets};packets={};role=None;expect={}
        for r in all_refs:
            q=Query.parse(r.packet);p=q.wire()
            if p not in scope or len(q.orientations)!=1 or q.uncertain or (q.scope,q.context,q.time)!=(spec.scope,spec.context,spec.time):raise ValueError('wrong explicit chart scope')
            o=q.orientations[0];rr=(o.predicate,o.from_role,o.to_role)
            if role is not None and role!=rr:raise ValueError('incompatible direction')
            role=rr;e=(r.anchor,r.identity)
            if p in expect and expect[p]!=e:raise ValueError('contradictory canonical expectation')
            expect[p]=e;packets[r]=p
        self.body=body;self.namespace=namespace;self.spec=spec;self.packets=packets;self.cache={};self._pool=_pool;self._metas={}
        if _pool is not None:
            if type(_pool)is not _CurrentFramePool:raise ValueError('private current frame pool required')
            _pool.qualify(body,namespace,packets.values())
        self.status='foreign_namespace'if body._owner.namespace!=namespace else 'insufficient_read_budget'if len(expect)>max_reads else 'ready'
    def ref_wire(self,r):
        return r.anchor,r.identity,sha256(self.packets[r]).hexdigest()
    def current(self,r):
        if self._pool is not None:self._pool.guard()
        if self.status!='ready':raise ValueError('unqualified explicit current scope')
        p=self.packets[r]
        if p not in self.cache:
            if self._pool is None:self.cache[p]=Receipt(p,self.body.read(p))
            else:
                frame,digest,size=self._pool.get(p);rc=Receipt(p,frame);self.cache[p]=rc;self._metas[p]=(rc.key,digest,size,rc.roles)
        rc=self.cache[p];return _field(rc.frame,rc,r,self.spec.labels,self.spec.key,self._metas.get(p))
    @property
    def source_calls(self):return len(self.cache)
    @property
    def source_inspected(self):return sum(r.frame.inspected for r in self.cache.values())
    @property
    def source_bytes(self):return sum(len(p)+(self._metas[p][2]if p in self._metas else len(v.frame.wire()))for p,v in self.cache.items())
