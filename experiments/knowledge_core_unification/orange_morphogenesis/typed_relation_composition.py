"""M305 source-qualified bounded traversal of typed HDC fields.
The graph is not used to select neighbors: each hop unbinds a role and
competes against the full atlas, then exact active source qualifies it.
Unobserved subjects or undecodable fields are unresolved, not false facts.
Returned paths are derived hypotheses with individual observed edge proofs,
not asserted new source observations or action capability. Detached research.
"""
from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
from collections import Counter
from .typed_semantic_microzone import RelationSource,RelationAtlas,RelationMicrozone
from .prepared_relation_prefix import admit_prefix
from .sharded_relation_role import ShardedRelationRole,as_path_witness

@dataclass(frozen=True)
class PathResult:
    owner_pin:str
    subject:str
    roles:tuple
    paths:tuple
    witnesses:tuple
    unresolved:tuple
    status:str
    inferred:bool=True
    execution_permitted:bool=False

class TypedRelationComposition:
    def __init__(self,atlas,sources,*,widths=(256,512,1024),split_fallback=False,prepared_prefix=False,shard_fallback=False):
        if type(atlas)is not RelationAtlas or type(widths)is not tuple or tuple(sorted(set(widths)))!=widths or not widths or any(type(w)is not int or not 1<=w<=atlas.width for w in widths) or type(split_fallback)is not bool or type(prepared_prefix)is not bool or type(shard_fallback)is not bool:raise ValueError('bounded atlas config')
        self.atlas=atlas;self.widths=widths;self.split_fallback=split_fallback;self.prepared_prefix=prepared_prefix;self.shard_fallback=shard_fallback;self._shards={};self._sources={};self._retired={};self._source_history={};self._hypernym_degree=None;self._zones={};self._cache={};self._lock=RLock()
        for s in sources:
            if type(s)is not RelationSource or s!=RelationSource.observe(s.subject,s.raw_pin,s.edges) or s.subject in self._sources or s.subject not in atlas.index or any(r not in atlas._roles or t not in atlas.index for r,t in s.edges):raise ValueError('source inventory')
            self._sources[s.subject]=s
        self._pin=sha256(repr((atlas.pin,widths,split_fallback,tuple(sorted((k,s.digest()) for k,s in self._sources.items())))).encode()).hexdigest()
        if prepared_prefix:self._pin=sha256((self._pin+":prepared-prefix-v1").encode()).hexdigest()
        if shard_fallback:self._pin=sha256((self._pin+":role-shard-fallback-v1").encode()).hexdigest()
    def pin(self):return self._pin
    def _current_hypernym_degree(self):
        """Owner-private lazy counter. Call under the same current lock."""
        with self._lock:
            if self._hypernym_degree is None:
                self._hypernym_degree=Counter(t for sid,s in self._sources.items() for r,t in s.edges if r=='hypernym' and (r,t) not in self._retired.get(sid,()))
            return self._hypernym_degree
    def _stage_degree(self,removed,added):
        if self._hypernym_degree is None:return None
        delta=Counter(added);delta.subtract(removed);out={}
        for t,d in delta.items():
            n=self._hypernym_degree[t]+d
            if n<0:raise ValueError('inconsistent current hypernym degree')
            if d:out[t]=n
        return out
    def _publish_degree(self,staged):
        if staged is None:return
        for t,n in staged.items():
            if n:self._hypernym_degree[t]=n
            else:self._hypernym_degree.pop(t,None)
    def _zone(self,subject,layout):
        key=(subject,layout)
        if key not in self._zones:
            s=self._sources[subject];z=RelationMicrozone(self.atlas,s,layout=layout)
            for r,t in sorted(self._retired.get(subject,set())):z.revoke(r,t,expected_pin=z.pin(),expected_source=s.digest())
            self._zones[key]=z
        return self._zones[key]
    def _read(self,subject,role):
        if subject not in self._sources:return None,'unobserved'
        key=(subject,role)
        if key in self._cache:return self._cache[key]
        for layout in ('joint','split') if self.split_fallback else ('joint',):
            z=self._zone(subject,layout)
            if not z.role_count(role):
                result=(None,'observed-empty');self._cache[key]=result;return result
            if self.prepared_prefix:
                r=admit_prefix(z,role,self.widths,expected_pin=z.pin())
                if r is not None:
                    result=(r,'qualified');self._cache[key]=result;return result
                continue
            for width in self.widths:
                q=z.hypotheses(role,width,expected_pin=z.pin());r=z.qualify(q,expected_pin=z.pin()) if q is not None else None
                if r is not None:
                    result=(r,'qualified');self._cache[key]=result;return result
        if self.shard_fallback:
            for buckets in (2,4,8):
                sk=(subject,role,buckets)
                if sk not in self._shards:
                    src=self._sources[subject];sh=ShardedRelationRole(self.atlas,src,role,buckets=buckets)
                    for rr,t in sorted(self._retired.get(subject,set())):
                        if rr==role:sh.revoke(t,expected_pin=sh.pin(),expected_source=src.digest())
                    self._shards[sk]=sh
                sh=self._shards[sk];x=sh.read(self.widths,expected_pin=sh.pin())
                if x is not None and x.targets:
                    result=(as_path_witness(x,role),'qualified');self._cache[key]=result;return result
        result=(None,'uncertain');self._cache[key]=result;return result
    def query(self,subject,roles,*,expected_pin,frontier_limit=64):
        with self._lock:
            if expected_pin!=self._pin:return None
            if subject not in self.atlas.index or type(roles)is not tuple or not 1<=len(roles)<=3 or any(r not in self.atlas._roles for r in roles) or type(frontier_limit)is not int or not 1<=frontier_limit<=(256 if len(roles)==1 else 64):raise ValueError('bounded typed path query')
            front=[(subject,)];witness={};unresolved=[]
            for depth,role in enumerate(roles):
                nxt=[]
                for path in front:
                    r,status=self._read(path[-1],role)
                    if status=='observed-empty':continue
                    if status!='qualified':unresolved.append((depth,path,status));continue
                    witness[(path[-1],role)]=r
                    nxt.extend(path+(target,) for target in r.candidate.targets)
                    if len(nxt)>frontier_limit:return PathResult(self._pin,subject,roles,(),tuple(sorted(witness.items())),((depth,(),'frontier-limit'),),'unresolved')
                front=sorted(set(nxt))
            return PathResult(self._pin,subject,roles,tuple(front),tuple(sorted(witness.items())),tuple(unresolved),'unresolved' if unresolved else 'complete-observed-inventory')
    def verify(self,result,*,expected_pin,frontier_limit=64):
        return type(result)is PathResult and result.owner_pin==expected_pin and expected_pin==self._pin and self.query(result.subject,result.roles,expected_pin=expected_pin,frontier_limit=frontier_limit)==result
    def admit_source(self,source,*,expected_pin):
        """Publish a newly observed subject row into the existing atlas.

        Source records are caller-observed inputs (not inferred path output).
        All targets must already have an atlas identity; no decoder changes.
        An existing subject cannot be overwritten by this operation.
        """
        with self._lock:
            if expected_pin!=self._pin or type(source)is not RelationSource or source!=RelationSource.observe(source.subject,source.raw_pin,source.edges) or source.subject in self._sources or source.subject not in self.atlas.index or any(r not in self.atlas._roles or t not in self.atlas.index for r,t in source.edges):raise ValueError('new current observed source required')
            next_pin=sha256(repr((self._pin,'admit-source-v1',source.subject,source.digest())).encode()).hexdigest()
            degree=self._stage_degree((),(t for r,t in source.edges if r=='hypernym'))
            self._sources[source.subject]=source;self._publish_degree(degree);self._pin=next_pin
            return self._pin
    def replace_source(self,source,*,expected_pin,expected_source):
        """Atomically replace a known subject by a newly observed snapshot.

        The trusted observation owner supplies the whole new source row, not
        an inferred prediction or a partial delta. Old source pin and owner
        generation are required, historical raw pins cannot be replayed.
        All previous version retirements expire only on new observation.
        Rebuild cached subject-local zones/shards, preserving unrelated ones.
        """
        with self._lock:
            if type(source)is not RelationSource or source!=RelationSource.observe(source.subject,source.raw_pin,source.edges):raise ValueError('canonical observed source required')
            subject=source.subject;old=self._sources.get(subject)
            if expected_pin!=self._pin or old is None or expected_source!=old.digest() or any(r not in self.atlas._roles or t not in self.atlas.index for r,t in source.edges):raise ValueError('current source and atlas required')
            seen=self._source_history.get(subject,set())|{old.raw_pin}
            if source.raw_pin in seen:raise ValueError('fresh observed version required')
            previous=self._retired.get(subject,set());stage_zones={};stage_shards={}
            for k,zone in self._zones.items():
                p,layout=k
                if p!=subject:continue
                check=RelationMicrozone(self.atlas,old,layout=layout)
                for r,t in sorted(previous):check.revoke(r,t,expected_pin=check.pin(),expected_source=old.digest())
                if check.pin()!=zone.pin() or check.diagnostic()!=zone.diagnostic():raise ValueError('inconsistent current role zone')
                stage_zones[k]=RelationMicrozone(self.atlas,source,layout=layout)
            for k,shard in self._shards.items():
                p,role,buckets=k
                if p!=subject:continue
                check=ShardedRelationRole(self.atlas,old,role,buckets=buckets)
                for r,t in sorted(previous):
                    if r==role:check.revoke(t,expected_pin=check.pin(),expected_source=old.digest())
                if check.pin()!=shard.pin():raise ValueError('inconsistent current shard zone')
                stage_shards[k]=ShardedRelationRole(self.atlas,source,role,buckets=buckets)
            next_pin=sha256(repr((self._pin,'replace-source-v1',subject,old.digest(),source.digest())).encode()).hexdigest()
            degree=self._stage_degree((t for r,t in old.edges if r=='hypernym' and (r,t) not in previous),(t for r,t in source.edges if r=='hypernym'))
            self._zones.update(stage_zones);self._shards.update(stage_shards);self._sources[subject]=source;self._publish_degree(degree)
            self._source_history[subject]=seen|{source.raw_pin};self._retired.pop(subject,None)
            for k in tuple(self._cache):
                if k[0]==subject:del self._cache[k]
            self._pin=next_pin;return next_pin
    def revoke(self,subject,role,target,*,expected_pin,expected_source):
        """Atomically stage only affected source-local derived zones.

        A failure in a later shard cannot leave an earlier joint zone
        modified under the original owner generation. Rebuild from the
        same observed source and retired edges; exact integer arithmetic.
        """
        with self._lock:
            s=self._sources.get(subject);edge=(role,target)
            if expected_pin!=self._pin or s is None or s.digest()!=expected_source or edge not in s.edges or edge in self._retired.get(subject,set()):raise ValueError('current observed edge required')
            previous=self._retired.get(subject,set());retired=previous|{edge};staged_zones={};staged_shards={}
            # Never mutate a currently published derived zone until every
            # affected candidate has reconstructed and withdrawn the edge.
            for k,old in self._zones.items():
                p,l=k
                if p!=subject:continue
                z=RelationMicrozone(self.atlas,s,layout=l)
                for rr,t in sorted(previous):z.revoke(rr,t,expected_pin=z.pin(),expected_source=expected_source)
                if z.pin()!=old.pin() or z.diagnostic()!=old.diagnostic():raise ValueError('inconsistent current role zone')
                z.revoke(role,target,expected_pin=z.pin(),expected_source=expected_source);staged_zones[k]=z
            for k,old in self._shards.items():
                p,r,b=k
                if p!=subject or r!=role:continue
                sh=ShardedRelationRole(self.atlas,s,role,buckets=b)
                for rr,t in sorted(previous):
                    if rr==role:sh.revoke(t,expected_pin=sh.pin(),expected_source=expected_source)
                if sh.pin()!=old.pin():raise ValueError('inconsistent current shard zone')
                sh.revoke(target,expected_pin=sh.pin(),expected_source=expected_source);staged_shards[k]=sh
            next_pin=sha256(repr((self._pin,subject,edge,expected_source)).encode()).hexdigest()
            # Publish both representations and the current source generation
            # under the same owner lock. Unrelated zone objects remain exact.
            degree=self._stage_degree((target,) if role=='hypernym' else (),())
            self._zones.update(staged_zones);self._shards.update(staged_shards);self._retired[subject]=retired;self._publish_degree(degree)
            for k in tuple(self._cache):
                if k[0]==subject:del self._cache[k]
            self._pin=next_pin;return next_pin
