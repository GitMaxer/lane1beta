"""Path-local immutable source commitments for Y276, independent logical root."""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import struct
from ..y276.bank import canonical

def H(b):return sha256(b).digest()
def key(source):
    if not isinstance(source,str) or not source:raise ValueError('source identifier')
    return int.from_bytes(H(b'Y277-key\0'+source.encode()),'big')
def bit(k,i):return (k>>(255-i))&1
def first_diff(a,b):
    if a==b:raise ValueError('equal keys')
    return 256-(a^b).bit_length()
def leaf_hash(source,value_hash):
    raw=source.encode()
    return H(b'Y277-leaf\0'+struct.pack('>I',len(raw))+raw+value_hash)
def branch_hash(i,l,r):return H(b'Y277-branch\0'+struct.pack('>H',i)+l+r)
EMPTY=H(b'Y277-empty\0')
def scope(owner,encoder,root):return H(b'Y277-owner\0'+canonical([owner,encoder])+root).hex()
@dataclass(frozen=True,slots=True)
class Leaf:
    source:str
    k:int
    value_hash:bytes
    h:bytes
@dataclass(frozen=True,slots=True)
class Branch:
    i:int
    left:object
    right:object
    k:int
    h:bytes

def leaf(source,value):
    vh=H(canonical(value));return Leaf(source,key(source),vh,leaf_hash(source,vh))
def branch(i,l,r):
    if bit(l.k,i)!=0 or bit(r.k,i)!=1:raise ValueError('branch sides')
    if isinstance(l,Branch) and l.i<=i or isinstance(r,Branch) and r.i<=i:raise ValueError('branch order')
    return Branch(i,l,r,l.k,branch_hash(i,l.h,r.h))
def path(node,k):
    steps=[]
    while isinstance(node,Branch):
        side=bit(k,node.i);steps.append((node,side));node=node.right if side else node.left
    return node,steps
def put(node,source,value):
    """Return a path-copied root and number of newly allocated nodes."""
    new=leaf(source,value)
    if node is None:return new,1
    old,steps=path(node,new.k)
    if old.k==new.k:
        if old.source!=new.source:raise ValueError('source hash collision')
        if old.h==new.h:return node,0
        out=new;prefix=steps;n=1
    else:
        i=first_diff(old.k,new.k);prefix=[p for p in steps if p[0].i<i]
        subtree=node if not prefix else (prefix[-1][0].right if prefix[-1][1] else prefix[-1][0].left)
        out=branch(i,subtree,new) if bit(new.k,i) else branch(i,new,subtree);n=2
    for p,side in reversed(prefix):
        out=branch(p.i,p.left,out) if side else branch(p.i,out,p.right);n+=1
    return out,n

def tree_root(node,owner,encoder):
    return scope(owner,encoder,EMPTY if node is None else node.h)
def proof(node,source):
    if node is None:return dict(leaf=None,steps=[])
    l,p=path(node,key(source))
    return dict(leaf=[l.source,l.value_hash.hex()],steps=[[b.i,(b.left if side else b.right).h.hex()] for b,side in p])
def verify(owner,encoder,root,source,p,value=None,*,absent=False):
    """Verify membership or non-membership relative to a trusted current root."""
    try:
        if p['leaf'] is None:
            return absent and not p['steps'] and root==scope(owner,encoder,EMPTY)
        other,vh=p['leaf'];v=bytes.fromhex(vh)
        if len(v)!=32 or (other==source)==absent:return False
        if not absent and (value is None or H(canonical(value))!=v):return False
        q=key(source);l=key(other);steps=p['steps']
        if len(steps)>256:return False
        prior=-1
        for i,sib in steps:
            if type(i) is not int or not prior<i<256 or len(bytes.fromhex(sib))!=32 or bit(q,i)!=bit(l,i):return False
            prior=i
        h=leaf_hash(other,v)
        for i,sib in reversed(steps):
            z=bytes.fromhex(sib);h=branch_hash(i,z,h) if bit(q,i) else branch_hash(i,h,z)
        return scope(owner,encoder,h)==root
    except (ValueError,TypeError,KeyError,AttributeError,OverflowError,UnicodeError):return False

def independent_root(mapping,owner,encoder):
    """Independent sorted recursive partition, no incremental node/path code."""
    items=sorted((key(s),s,H(canonical(v))) for s,v in mapping.items())
    if any(a[0]==b[0] for a,b in zip(items,items[1:])):raise ValueError('source hash collision')
    def fold(items):
        if len(items)==1:return leaf_hash(items[0][1],items[0][2])
        i=first_diff(items[0][0],items[-1][0]);k=next(j for j,x in enumerate(items) if bit(x[0],i))
        return branch_hash(i,fold(items[:k]),fold(items[k:]))
    return scope(owner,encoder,fold(items) if items else EMPTY)

def update_root(owner,encoder,current,source,p,old_value,new_value):
    """Update an existing authenticated logical leaf using only its current proof.

    This is root arithmetic, not authorization to revise/revoke a source.
    The caller must enforce source revision rules and publish the root atomically.
    """
    if not verify(owner,encoder,current,source,p,old_value):raise ValueError('stale or invalid source proof')
    k=key(source);vh=H(canonical(new_value));h=leaf_hash(source,vh)
    for i,sib in reversed(p['steps']):
        z=bytes.fromhex(sib);h=branch_hash(i,z,h) if bit(k,i) else branch_hash(i,h,z)
    return scope(owner,encoder,h),dict(leaf=[source,vh.hex()],steps=[list(x) for x in p['steps']])
