"""Research-only guarded local role edit; NumPy mirror of pinned VSA operators."""
from dataclasses import dataclass
import hashlib
import numpy as np

ROLES=('AGENT','ACTION','RECIPIENT','OBJECT')
PERMS=((1,0,2,3,4,5,6,7),(2,1,0,3,4,5,6,7),(3,1,2,0,4,5,6,7),(4,1,2,3,0,5,6,7))
SHIFTS=(0,64,128,192)
BITS=((0,3,7),(1,4,8),(2,5,9),(3,6,10))
IDX=np.arange(2048,dtype=np.int64)
MASKS=tuple(np.where(((IDX>>a)^(IDX>>b)^(IDX>>c))&1,-1,1).astype(np.int8).reshape(8,256) for a,b,c in BITS)

def require(condition,msg):
    if not condition: raise ValueError(msg)

def check(x):
    require(isinstance(x,np.ndarray) and x.dtype==np.int8 and x.shape==(8,256),'invalid sparse shape/dtype')
    require(np.all((x==0)|(x==1)) and np.all(x.sum(1)==5),'invalid sparse basis')
    return x

def code(span):
    # Explicit experimental span encoder, NOT the native BPE encoder.
    b=(','.join(map(str,span))).encode()
    x=np.zeros((8,256),dtype=np.int8)
    for i in range(8):
        s=sorted(range(256),key=lambda j:hashlib.sha256(b+bytes([i,j])).digest())[:5]
        x[i,s]=1
    return x

def bind(x,role):
    i=ROLES.index(role)
    return np.roll(x[list(PERMS[i])],SHIFTS[i],axis=1)*MASKS[i]

def unbind(x,role):
    i=ROLES.index(role)
    y=np.roll(x*MASKS[i],-SHIFTS[i],axis=1)
    return y[np.argsort(PERMS[i])]

def slot(x,role):
    return bind(2*check(x)-1,role)

def bundle(values):
    require(set(values)==set(ROLES),'complete four roles required')
    return np.sum([slot(values[r],r) for r in ROLES],axis=0,dtype=np.int16).astype(np.int8)

def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()

@dataclass(frozen=True)
class Receipt:
    owner:str
    epoch:int
    role:str
    bundle_sha:str
    old_sha:str
    new_sha:str

class Record:
    """Detached reference. Authorized receipts are trusted inputs, not signatures."""
    def __init__(self,owner,values):
        require(bool(owner),'owner required')
        self.owner=owner; self.epoch=0
        self._values={r:check(x).copy() for r,x in values.items()}
        self._bundle=bundle(self._values)
    @property
    def aggregate(self): return self._bundle.copy()
    def read_slot(self,r):return self._values[r].copy()
    def edit(self,receipt,new):
        new=check(new)
        r=receipt.role
        require(r in ROLES and receipt.owner==self.owner and receipt.epoch==self.epoch,'wrong role/owner/epoch')
        old=self._values[r]
        require(receipt.bundle_sha==digest(self._bundle) and receipt.old_sha==digest(old) and receipt.new_sha==digest(new),'stale/mismatched content')
        # Compute before commit; check binary count and exact aggregate range.
        change=bind(2*(new-old),r)
        idx=np.nonzero(change)
        updated=self._bundle.copy()
        updated[idx]=updated[idx].astype(np.int16)+change[idx].astype(np.int16)
        require(np.all(np.abs(updated)<=4),'invalid aggregate range')
        self._values[r]=new.copy();self._bundle=updated.astype(np.int8);self.epoch+=1

def receipt(record,role,new):
    # Harness stands in for independently authorized source receipt.
    return Receipt(record.owner,record.epoch,role,digest(record.aggregate),digest(record.read_slot(role)),digest(new))

def cleanup(x,role,basis):
    # Same full candidate access for every comparator. Return opaque code index only.
    v=unbind(x,role).astype(np.int32).reshape(-1)
    scores=np.stack([(2*b.astype(np.int32)-1).reshape(-1) for b in basis])@v
    m=scores.max(); idx=np.flatnonzero(scores==m)
    return int(idx[0]) if len(idx)==1 else None
