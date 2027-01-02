"""Private call-local typed facet source scope, no persistent receipt lease."""
from hashlib import sha256
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query
from ..goa_orange.cross_space import RegionSpec,Receipt
from .observed_facet_bounds import FacetRequest,_bounded_name
from .role_refinement import _field

class _CurrentFacetScope:
    def __init__(self,body,namespace,spec,refs,candidates,max_reads):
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
        self.body=body;self.namespace=namespace;self.spec=spec;self.packets=packets;self.cache={}
        self.status='foreign_namespace'if body._owner.namespace!=namespace else 'insufficient_read_budget'if len(expect)>max_reads else 'ready'
    def ref_wire(self,r):
        return r.anchor,r.identity,sha256(self.packets[r]).hexdigest()
    def current(self,r):
        if self.status!='ready':raise ValueError('unqualified explicit current scope')
        p=self.packets[r]
        if p not in self.cache:self.cache[p]=Receipt(p,self.body.read(p))
        rc=self.cache[p];return _field(rc.frame,rc,r,self.spec.labels,self.spec.key)
    @property
    def source_calls(self):return len(self.cache)
    @property
    def source_inspected(self):return sum(r.frame.inspected for r in self.cache.values())
    @property
    def source_bytes(self):return sum(len(p)+len(v.frame.wire())for p,v in self.cache.items())
