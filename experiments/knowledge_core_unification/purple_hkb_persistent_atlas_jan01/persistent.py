"""Immutable deterministic treap mappings and ordered Evidence buckets.

Merkle digests are canonical local content commitments, not signatures.
Actual Entry/Pin/Evidence objects are shared by identity. No duplicate raw
source or numerical fact value is stored. Small witness buckets use tuples;
large buckets use path-copy treaps keyed by history ordinal.
"""
from collections.abc import Mapping,Sequence
from dataclasses import dataclass
from hashlib import sha256
from struct import pack
from ...hmce.typed_atlas.typed_atlas import (
    Anchor,Entry,Evidence,IdentityWitness,Category,Parameter,Event,canonical,
)
from ..hkb.contract import require
ZERO=bytes(32)
SMALL=16
def H(data):return sha256(data).digest()
def pin_wire(p):return [p.owner.namespace,p.source_id,p.revision,p.group,p.raw_sha,p.claim_sha]
def span(s):return [s.start,s.end,s.literal.hex()]
def obs_wire(o):
    if type(o)is IdentityWitness:return ["identity",o.anchor.digest,span(o.span)]
    if type(o)is Category:return ["category",o.anchor.digest,o.axis,o.label,o.present,span(o.witness)]
    if type(o)is Parameter:return ["parameter",o.anchor.digest,o.axis,o.unit,type(o.low).__name__,repr(o.low),repr(o.high),span(o.witness)]
    require(type(o)is Event,"typed evidence")
    return ["event",o.event_id,o.predicate,[[r.role,r.anchor.digest,span(r.span)]for r in o.roles],o.present,
            span(o.witness),[[c.axis,c.label,span(c.span)]for c in o.contexts]]
def key_wire(k):
    if type(k)is str:return b"s"+k.encode()
    if type(k)is int:
        require(0<=k<2**64,"persistent integer key")
        return b"i"+pack(">Q",k)
    require(type(k)is tuple,"persistent key")
    parts=[]
    def field(v):
        b=v.encode();return pack(">H",len(b))+b
    for x in k:
        if type(x)is Anchor:parts.append(b"a"+field(x.namespace)+field(x.opaque_id)+bytes.fromhex(x.digest))
        else:
            require(type(x)is str,"typed tuple key");parts.append(b"s"+field(x))
    return b"t"+b"".join(parts)
@dataclass(frozen=True,slots=True)
class WitnessRef:
    order:int
    evidence:Evidence
    digest:bytes
    @classmethod
    def make(cls,order,w):
        require(type(w)is Evidence,"typed witness reference")
        return cls(order,w,H(b"W"+canonical([pin_wire(w.pin),obs_wire(w.observation),order])))
def value_digest(v):
    if type(v)is Entry:return H(b"E"+canonical(pin_wire(v.pin)))
    if type(v)is WitnessRef:return v.digest
    if type(v)is WitnessBucket:return v.seal
    if type(v)is int:return H(b"I"+pack(">Q",v))
    raise ValueError("untyped persistent value")
@dataclass(frozen=True,slots=True)
class Node:
    key:object
    wire:bytes
    priority:int
    value:object
    vd:bytes
    left:object
    right:object
    digest:bytes
    size:int
def digest(n):return ZERO if n is None else n.digest
def size(n):return 0 if n is None else n.size
def rank(n):return n.priority,n.wire
def mk(key,wire,priority,value,vd,left=None,right=None):
    return Node(key,wire,priority,value,vd,left,right,H(b"N"+pack(">I",len(wire))+wire+vd+digest(left)+digest(right)),1+size(left)+size(right))
def copy(n,left,right,value=None,vd=None):
    return mk(n.key,n.wire,n.priority,n.value if value is None else value,n.vd if vd is None else vd,left,right)
def put(n,key,wire,p,v,vd):
    if n is None:return mk(key,wire,p,v,vd),1
    if wire==n.wire:
        require(key==n.key,"foreign canonical key collision")
        if n.value is v:return n,0
        return copy(n,n.left,n.right,v,vd),1
    if wire<n.wire:
        child,c=put(n.left,key,wire,p,v,vd)
        if child is n.left:return n,c
        if rank(child)<rank(n):
            right=copy(n,child.right,n.right);return copy(child,child.left,right),c+2
        return copy(n,child,n.right),c+1
    child,c=put(n.right,key,wire,p,v,vd)
    if child is n.right:return n,c
    if rank(child)<rank(n):
        left=copy(n,n.left,child.left);return copy(child,left,child.right),c+2
    return copy(n,n.left,child),c+1
def merge(a,b):
    if a is None:return b,0
    if b is None:return a,0
    if rank(a)<rank(b):
        r,c=merge(a.right,b);return copy(a,a.left,r),c+1
    l,c=merge(a,b.left);return copy(b,l,b.right),c+1
def remove(n,key,wire):
    if n is None:raise KeyError(key)
    if wire==n.wire:
        if key!=n.key:raise KeyError(key)
        return merge(n.left,n.right)
    if wire<n.wire:
        l,c=remove(n.left,key,wire);return copy(n,l,n.right),c+1
    r,c=remove(n.right,key,wire);return copy(n,n.left,r),c+1
def walk(n):
    if n is None:return
    yield from walk(n.left);yield n;yield from walk(n.right)
@dataclass(frozen=True,slots=True)
class PMap(Mapping):
    root:Node|None=None
    @property
    def seal(self):return digest(self.root)
    def __len__(self):return size(self.root)
    def __iter__(self):return (n.key for n in walk(self.root))
    def items(self):return ((n.key,n.value)for n in walk(self.root))
    def values(self):return (n.value for n in walk(self.root))
    def __getitem__(self,k):
        w=key_wire(k);n=self.root
        while n is not None:
            if w==n.wire:
                if n.key==k:return n.value
                break
            n=n.left if w<n.wire else n.right
        raise KeyError(k)
    def set(self,k,v):
        wire=key_wire(k);p=int.from_bytes(H(wire)[:8],"big")
        root,count=put(self.root,k,wire,p,v,value_digest(v));return PMap(root),count
    def delete(self,k):
        root,count=remove(self.root,k,key_wire(k));return PMap(root),count
    @classmethod
    def bulk(cls,pairs):
        records=[]
        for key,v in pairs:
            w=key_wire(key);records.append([key,w,int.from_bytes(H(w)[:8],"big"),v,value_digest(v),None,None])
        records.sort(key=lambda r:r[1]);stack=[];previous=None
        for r in records:
            require(previous!=r[1],"duplicate canonical key");previous=r[1];last=None
            while stack and (r[2],r[1])<(stack[-1][2],stack[-1][1]):last=stack.pop()
            r[5]=last
            if stack:stack[-1][6]=r
            stack.append(r)
        def freeze(r):
            return None if r is None else mk(*r[:5],freeze(r[5]),freeze(r[6]))
        return cls(freeze(stack[0]) if stack else None)
    def nth(self,i):
        require(type(i)is int and 0<=i<len(self),"persistent ordinal")
        n=self.root
        while n is not None:
            s=size(n.left)
            if i==s:return n.value
            if i<s:n=n.left
            else:i-=s+1;n=n.right
        raise IndexError(i)
def same_map(expected,actual,values):
    """Check semantic seal plus exact value/reference identity; shared paths O(1)."""
    require(type(expected)is PMap and type(actual)is PMap and expected.seal==actual.seal,"persistent root mismatch")
    def visit(a,b):
        if a is b:return 1
        require(a is not None and b is not None and a.wire==b.wire and a.key==b.key
                and a.digest==b.digest and a.size==b.size,"persistent path mismatch")
        values(a.key,a.value,b.value)
        return 1+visit(a.left,b.left)+visit(a.right,b.right)
    return visit(expected.root,actual.root)
@dataclass(frozen=True,slots=True)
class WitnessBucket(Sequence):
    small:tuple|None
    large:PMap|None
    seal:bytes
    @classmethod
    def make(cls,refs):
        refs=tuple(refs)
        require(all(a.order<b.order for a,b in zip(refs,refs[1:])),"ordered exact witnesses")
        if len(refs)<=SMALL:return cls(refs,None,H(b"b"+b"".join(pack(">Q",r.order)+r.digest for r in refs)))
        p=PMap.bulk((r.order,r)for r in refs);return cls(None,p,H(b"B"+p.seal))
    def __len__(self):return len(self.small) if self.small is not None else len(self.large)
    def refs(self):return iter(self.small) if self.small is not None else self.large.values()
    def __iter__(self):return (r.evidence for r in self.refs())
    def __getitem__(self,i):
        if type(i)is slice:return tuple(self)[i]
        if i<0:i+=len(self)
        if not 0<=i<len(self):raise IndexError(i)
        return (self.small[i] if self.small is not None else self.large.nth(i)).evidence
    def at(self,order):
        if self.small is not None:return next((r for r in self.small if r.order==order),None)
        return self.large.get(order)
    def add(self,r):
        require(self.at(r.order)is None,"duplicate evidence ordinal")
        if self.small is not None:
            b=WitnessBucket.make(sorted((*self.small,r),key=lambda x:x.order));return b,1 if b.large is None else len(b.large)
        p,c=self.large.set(r.order,r);return WitnessBucket(None,p,H(b"B"+p.seal)),c
    def delete(self,order,pin,obs):
        r=self.at(order)
        require(r is not None and r.evidence.pin is pin and r.evidence.observation is obs,"exact old evidence identity")
        if self.small is not None:return WitnessBucket.make(x for x in self.small if x is not r),1
        p,c=self.large.delete(order)
        return (WitnessBucket.make(p.values()) if len(p)<=SMALL else WitnessBucket(None,p,H(b"B"+p.seal))),c
def same_bucket(a,b):
    if a is b:return 1
    require(type(a)is WitnessBucket and type(b)is WitnessBucket and a.seal==b.seal and len(a)==len(b),"witness bucket root mismatch")
    if a.small is not None:
        require(b.small is not None and all(x is y for x,y in zip(a.small,b.small)),"changed witness reference identity");return len(a)
    def exact(k,x,y):require(x is y,"changed witness reference identity")
    return same_map(a.large,b.large,exact)
@dataclass(frozen=True,slots=True)
class History(Sequence):
    mapping:PMap
    def __len__(self):return len(self.mapping)
    def __iter__(self):return self.mapping.values()
    def __getitem__(self,i):
        if type(i)is slice:return tuple(self)[i]
        if i<0:i+=len(self)
        if not 0<=i<len(self):raise IndexError(i)
        return self.mapping[i]
    @property
    def seal(self):return self.mapping.seal
    def append(self,v):
        p,c=self.mapping.set(len(self),v);return History(p),c
