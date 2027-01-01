"""Path-copy fixed-size binary Merkle tree; structural sharing, not signatures."""
from dataclasses import dataclass
from hashlib import sha256

ZERO="0"*64

def combine(a,b):
    return sha256((a+b).encode()).hexdigest()

@dataclass(frozen=True)
class Node:
    digest:str
    left:object=None
    right:object=None
    value:object=None

def seal(node):return node.digest if node is not None else ZERO

def get(root,index,depth):
    if type(index) is not int or index<0 or index>=1<<depth:raise ValueError("tree bounds")
    n=root
    for bit in reversed(range(depth)):
        if n is None:return None
        if n.digest!=combine(seal(n.left),seal(n.right)):raise ValueError("tree integrity")
        n=n.right if (index>>bit)&1 else n.left
    if n is not None and n.digest!=n.value.seal:raise ValueError("leaf integrity")
    return n.value if n is not None else None

def put(root,index,depth,value,value_digest):
    if type(index) is not int or index<0 or index>=1<<depth:raise ValueError("tree bounds")
    if depth==0:
        if value is None:return None,1
        return Node(value_digest,value=value),1
    left=root.left if root else None;right=root.right if root else None
    if index>>(depth-1):
        right,count=put(right,index&(2**(depth-1)-1),depth-1,value,value_digest)
    else:left,count=put(left,index,depth-1,value,value_digest)
    if left is None and right is None:return None,count+1
    return Node(combine(seal(left),seal(right)),left,right),count+1

def changed(old,new,depth,prefix=0):
    """Compare committed roots; visit only differing paths, return leaf indices/count."""
    if old is new or seal(old)==seal(new):return (),1
    if depth==0:
        if any(node is not None and node.digest!=node.value.seal for node in (old,new)):
            raise ValueError("delta leaf integrity")
        return (prefix,),1
    if any(node is not None and node.digest!=combine(seal(node.left),seal(node.right)) for node in (old,new)):
        raise ValueError("delta path integrity")
    l,lc=changed(old.left if old else None,new.left if new else None,depth-1,prefix)
    r,rc=changed(old.right if old else None,new.right if new else None,depth-1,prefix+2**(depth-1))
    return l+r,lc+rc+1

def leaves(root,depth,prefix=0):
    if root is None:return
    if depth==0:
        yield prefix,root.value;return
    yield from leaves(root.left,depth-1,prefix)
    yield from leaves(root.right,depth-1,prefix+2**(depth-1))

def nodes(root):
    if root is None:return 0
    return 1+nodes(root.left)+nodes(root.right)

def put_many(root,depth,updates):
    """Batch path-copy: each common ancestor constructed once."""
    if any(type(i) is not int or i<0 or i>=1<<depth for i in updates):
        raise ValueError("tree bounds")
    def visit(node,d,items):
        if not items:return node,0
        if d==0:
            value,commit=items[0][1]
            return (Node(commit,value=value) if value is not None else None),1
        bit=1<<(d-1)
        left,right=[],[]
        for i,v in items:
            (right if i&bit else left).append((i,v))
        l,lc=visit(node.left if node else None,d-1,left)
        r,rc=visit(node.right if node else None,d-1,right)
        return (Node(combine(seal(l),seal(r)),l,r) if l is not None or r is not None else None),lc+rc+1
    return visit(root,depth,tuple(sorted(updates.items())))
