"""A58 source-key geometry routing with a fixed global/local band budget.

Key-only fitted median tree; opaque IDs and missing value not used to route.
Variable integer allocations are a chart revision, not a local update;
a value-only replace with same keys preserves the frozen layout.
"""
from dataclasses import dataclass
import numpy as np
from .geometry import immutable
from .role_binding import RoleBinding

@dataclass(frozen=True)
class MedianTree:
    nodes:tuple
    leaves:int
    def __post_init__(self):
        if type(self.leaves)is not int or self.leaves not in (2,4) or type(self.nodes)is not tuple or len(self.nodes)!=self.leaves-1:raise ValueError("two/four fitted spatial charts")
        out=[]
        for node in self.nodes:
            if type(node)is not tuple or len(node)!=4:raise ValueError("canonical median node")
            d,t,lo,hi=node;d=np.asarray(d,float)
            if d.ndim!=1 or not len(d)or (out and d.shape!=out[0][0].shape)or not np.isfinite(d).all()or not np.isfinite(t)or abs(np.linalg.norm(d)-1)>1e-8:raise ValueError("finite unit split geometry")
            out.append((immutable(d),float(t),int(lo),int(hi)))
        object.__setattr__(self,"nodes",tuple(out))
    @classmethod
    def fit(cls,x,leaves):
        X=np.asarray(x,float)
        if X.ndim!=2 or len(X)<leaves or not np.isfinite(X).all()or type(leaves)is not int or leaves not in (2,4):raise ValueError("two/four fitted spatial charts")
        nodes=[]
        def rec(indices,depth):
            if depth==0:return
            if len(indices)<2:raise ValueError("degenerate calibration chart")
            a=X[indices];center=a.mean(0);_,_,v=np.linalg.svd(a-center,full_matrices=False)
            d=v[0];j=np.argmax(abs(d));d=d if d[j]>=0 else -d
            p=a@d;order=np.argsort(p,kind='stable');m=len(order)//2
            # Fixed coordinate threshold, ties are truthfully deterministic.
            t=float((p[order[m-1]]+p[order[m]])*.5);node=len(nodes)
            nodes.append(None);lo=len(nodes);rec(indices[order[:m]],depth-1);hi=len(nodes);rec(indices[order[m:]],depth-1)
            nodes[node]=(immutable(d),t,lo if depth>1 else -1,hi if depth>1 else -1)
        rec(np.arange(len(X)),1 if leaves==2 else 2)
        return cls(tuple(nodes),leaves)
    def route(self,x):
        a=np.asarray(x,float)
        if a.shape[-1:]!=self.nodes[0][0].shape or not np.isfinite(a).all():raise ValueError("matching key geometry")
        p=(a@self.nodes[0][0]>=self.nodes[0][1]).astype(int)
        if self.leaves==2:return p
        r=np.where(p==0,a@self.nodes[1][0]>=self.nodes[1][1],a@self.nodes[2][0]>=self.nodes[2][1])
        return p*2+r.astype(int)
    @property
    def bytes(self):return sum(d.nbytes+8 for d,t,lo,hi in self.nodes)

def allocate(counts,bands,*,adaptive):
    c=np.asarray(counts)
    if c.ndim!=1 or c.dtype.kind not in 'iu' or np.any(c<0)or type(bands)is not int or not 1<=bands<=8 or type(adaptive)is not bool:raise ValueError("bounded observed counts and bands")
    if len(c) not in (2,4)or c.sum()==0:raise ValueError("two/four nonempty source atlas partitions")
    if not adaptive:
        q=np.full(len(c),bands//len(c),int);q[:bands%len(c)]+=1;return tuple(map(int,q))
    # Allocate each band greedily from observed load/(assigned+1).
    # Small occupied cells can receive zero bands: refusal or the global
    # prefix is then necessary. No target object needed.
    out=np.zeros(len(c),int)
    for _ in range(bands):
        # Greedy largest load/(next bands); empty shards get none.
        j=int(np.argmax(c/(out+1)));out[j]+=1
    return tuple(map(int,out))

class LocalBands:
    def __init__(self,phase,tree,*,global_bands,adaptive):
        if type(global_bands)is not int or global_bands not in (0,1)or type(adaptive)is not bool:raise ValueError("fixed global prefix plus local charts")
        if phase.width//64<=global_bands:raise ValueError("local budget")
        self.phase=phase;self.tree=tree;self.global_bands=global_bands;self.adaptive=adaptive
        self.n=phase.width//64
    def keys(self,keys):
        z=self.phase.z[keys];return z[...,0,self.phase.perm[0]]*z[...,1,self.phase.perm[1]]
    def route(self,keys):
        return self.tree.route(RoleBinding.real(self.keys(keys)[...,:32]))
    def encode(self,bank):
        keys=self.keys(bank[:,:2]);v=self.phase.v[bank[:,2]];bound=keys*v
        route=self.route(bank[:,:2]);counts=np.bincount(route,minlength=self.tree.leaves)
        alloc=allocate(counts,self.n-self.global_bands,adaptive=self.adaptive)
        # 32 complex coords / band. Literal first64 global prefix. Local
        # chunks are independent source sums over same canonical extra bands.
        p=self.global_bands*32;out=[bound[:,:p].sum(0)]
        for j,k in enumerate(alloc):out.append(bound[route==j,p:p+32*k].sum(0))
        C=np.concatenate(out).astype(np.complex64)
        assert len(C)==self.phase.width//2
        return C,alloc,counts
    def query(self,C,alloc,counts,key,*,weight):
        if weight not in (0.,.5,1.):raise ValueError("explicit load weighting")
        j=int(self.route(key));k=alloc[j];p=self.global_bands*32
        if p+k*32==0:return None
        g=C[:p]/max(int(np.sum(counts)),1)**weight
        start=p+sum(alloc[:j])*32
        l=C[start:start+k*32]/max(int(counts[j]),1)**weight
        z=np.concatenate((g,l))*np.conj(self.keys(key)[:p+k*32])
        return RoleBinding.real(z)
