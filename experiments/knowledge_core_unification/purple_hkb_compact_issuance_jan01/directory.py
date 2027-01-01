"""Same canonical Merkle root with packed proof/mask and slotted immutable nodes."""
from dataclasses import dataclass
from hashlib import sha256
from ..hkb.contract import encode
from ..purple_hkb_delta_issuance_jan01.directory import DEPTH,bucket_id,descriptor

ZERO=bytes(32)
def digest(n):return n.digest if n is not None else ZERO
def seal(n):return digest(n).hex()
def combine(a,b):return sha256((digest(a).hex()+digest(b).hex()).encode()).digest()

@dataclass(frozen=True,slots=True)
class Node:
    digest:bytes
    left:object=None
    right:object=None
    value:object=None

@dataclass(frozen=True,slots=True)
class Bucket:
    records:tuple
    @property
    def seal(self):
        # Canonical historical encoding (not a different root convention).
        return sha256(encode([(k,(hex(m),p.hex())) for k,m,p in self.records])).digest()

def get(root,i):
    n=root
    for bit in reversed(range(DEPTH)):
        if n is None:return None
        if n.digest!=combine(n.left,n.right):raise ValueError("tree integrity")
        n=n.right if (i>>bit)&1 else n.left
    if n is not None and n.digest!=n.value.seal:raise ValueError("leaf integrity")
    return n.value if n is not None else None

def apply(root,changes):
    buckets={}
    for key,value in changes.items():
        i=bucket_id(key)
        if i not in buckets:
            b=get(root,i)
            buckets[i]={k:(m,p) for k,m,p in b.records} if b else {}
        rows=buckets[i]
        if value is None:rows.pop(key,None)
        else:
            mask,proof=value
            rows[key]=(int(mask,16),bytes.fromhex(proof))
    updates={i:Bucket(tuple((k,*v) for k,v in sorted(rows.items()))) if rows else None for i,rows in buckets.items()}
    def visit(node,d,items):
        if not items:return node,0
        if d==0:
            b=items[0][1]
            return (Node(b.seal,value=b) if b else None),1
        bit=1<<(d-1);left=[];right=[]
        for i,v in items:(right if i&bit else left).append((i,v))
        l,lc=visit(node.left if node else None,d-1,left)
        r,rc=visit(node.right if node else None,d-1,right)
        return (Node(combine(l,r),l,r) if l or r else None),lc+rc+1
    return visit(root,DEPTH,tuple(sorted(updates.items())))

def lookup(root,key):
    b=get(root,bucket_id(key))
    if b:
        for k,m,p in b.records:
            if k==key:return hex(m),p.hex()
    return None

def records(root):
    if root is None:return {}
    if root.value:return {k:(hex(m),p.hex()) for k,m,p in root.value.records}
    return records(root.left)|records(root.right)
