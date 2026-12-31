"""M314 role-local microzone shards for high-degree observed relations.
Deterministic source target hash partitions observations at write; each
shard still competes across the full atlas at read, not a bucket shortlist.
Every occupied shard must independently qualify; no fill from source list.
Atomic role receipt includes all per-shard observed edge proofs. Detached.
"""
from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
from .typed_semantic_microzone import RelationSource,RelationAtlas,RelationMicrozone
from .prepared_relation_prefix import admit_prefix

@dataclass(frozen=True)
class ShardedRoleReceipt:
    owner_pin:str
    role:str
    targets:tuple
    parts:tuple
    total_width:int
    max_width:int

class ShardedRelationRole:
    def __init__(self,atlas,source,role,*,buckets):
        if type(atlas)is not RelationAtlas or type(source)is not RelationSource or source!=RelationSource.observe(source.subject,source.raw_pin,source.edges) or role not in atlas._roles or type(buckets)is not int or buckets not in (2,4,8,16):raise ValueError('bounded role shards')
        self.atlas=atlas;self.source=source;self.role=role;self.buckets=buckets;self._lock=RLock();self._active={t for r,t in source.edges if r==role};self._retired=set();self._zones={};self._shard_sources={}
        if any(t not in atlas.index for t in self._active):raise ValueError('foreign source target')
        for b in range(buckets):
            targets={t for t in self._active if self.bucket(t)==b}
            if targets:
                s=RelationSource.observe(source.subject,source.raw_pin,[(role,t) for t in targets]);self._shard_sources[b]=s;self._zones[b]=RelationMicrozone(atlas,s,layout='split')
        self._pin=self._make_pin()
    def bucket(self,t):return int.from_bytes(sha256(t.encode()).digest()[:8],'little')%self.buckets
    def _make_pin(self):return sha256(repr((self.atlas.pin,self.source.digest(),self.role,self.buckets,tuple(sorted(self._retired)),tuple((b,z.pin()) for b,z in sorted(self._zones.items())))).encode()).hexdigest()
    def pin(self):return self._pin
    def read(self,widths,*,expected_pin):
        with self._lock:
            if expected_pin!=self._pin:return None
            parts=[];targets=[]
            for b,z in sorted(self._zones.items()):
                if not z.role_count(self.role):continue
                x=admit_prefix(z,self.role,widths,expected_pin=z.pin())
                if x is None:return None
                if any(self.bucket(t)!=b for t in x.candidate.targets):return None
                parts.append((b,x));targets.extend(x.candidate.targets)
            if len(set(targets))!=len(targets) or set(targets)!=self._active:return None
            return ShardedRoleReceipt(self._pin,self.role,tuple(sorted(targets)),tuple(parts),sum(x.candidate.width for b,x in parts),max([x.candidate.width for b,x in parts],default=0))
    def verify(self,x,widths,*,expected_pin):return type(x)is ShardedRoleReceipt and x.owner_pin==expected_pin and self.read(widths,expected_pin=expected_pin)==x
    def revoke(self,target,*,expected_pin,expected_source):
        with self._lock:
            if expected_pin!=self._pin or expected_source!=self.source.digest() or target not in self._active:raise ValueError('stale or absent source target')
            b=self.bucket(target);z=self._zones[b];z.revoke(self.role,target,expected_pin=z.pin(),expected_source=self._shard_sources[b].digest());self._active.remove(target);self._retired.add(target);self._pin=self._make_pin();return self._pin

@dataclass(frozen=True)
class ShardedPathWitness:
    candidate:object
    source_proof:tuple
    shards:ShardedRoleReceipt

def as_path_witness(receipt,role):
    """Keep every independently qualified shard attached to composition."""
    from .typed_semantic_microzone import RelationCandidate
    if type(receipt)is not ShardedRoleReceipt or receipt.role!=role or not receipt.parts:raise ValueError('qualified observed shards')
    parts=receipt.parts;proof={}
    for b,x in parts:
        for t,p in zip(x.candidate.targets,x.source_proof):
            if t in proof:raise ValueError('duplicate shard target')
            proof[t]=p
    if tuple(sorted(proof))!=receipt.targets:raise ValueError('incomplete shard proof')
    c=RelationCandidate(receipt.owner_pin,role,receipt.max_width,'role-shards',receipt.targets,min(x.candidate.support for b,x in parts),min(x.candidate.margin for b,x in parts));return ShardedPathWitness(c,tuple(proof[t] for t in receipt.targets),receipt)
