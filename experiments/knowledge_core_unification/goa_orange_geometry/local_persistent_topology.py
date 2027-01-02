"""Exact bounded finite Vietoris–Rips H0/H1, detached local geometry.

Only proximity complex of supplied observed points; no knowledge graph search,
new facts, native processing, or claims of underlying manifold reconstruction.
"""
from dataclasses import dataclass
import functools,itertools,time
import numpy as np

MAX_POINTS=32
CLOUD_POINTS=24


@dataclass(frozen=True)
class Persistence:
    h0:np.ndarray # finite H0 death values, births at zero
    h1:np.ndarray # positive finite [birth,death] rows
    points:int
    edges:int
    triangles:int
    xor_reductions:int
    pivot_columns:int
    numeric_workspace_bytes:int
    logical_pivot_payload_bytes:int

    @property
    def longest_loop(self):return float(np.max(self.h1[:,1]-self.h1[:,0])) if len(self.h1) else 0.


@functools.lru_cache(maxsize=MAX_POINTS)
def _indices(n):
    edges=np.asarray(list(itertools.combinations(range(n),2)),dtype=np.int64);tri=np.asarray(list(itertools.combinations(range(n),3)),dtype=np.int64).reshape(-1,3)
    edges.flags.writeable=False;tri.flags.writeable=False;return edges,tri


def _checked(points):
    a=np.asarray(points,dtype=np.float64)
    if a.ndim!=2 or not 2<=len(a)<=MAX_POINTS or not 1<=a.shape[1]<=8 or not np.isfinite(a).all() or np.max(np.abs(a))>1e6:raise ValueError('unsupported finite local point cloud')
    return a


def normalize_cloud(points):
    a=_checked(points);x=a-a.mean(0);r=float(np.sqrt(np.mean(np.sum(x*x,axis=1))))
    return (x/r if r>1e-12 else np.zeros_like(x)),r


def persistent_h0_h1(points):
    a=_checked(points);n=len(a);edges,tri=_indices(n);diff=a[:,None,:]-a[None,:,:];d=np.linalg.norm(diff,axis=2);ev=d[edges[:,0],edges[:,1]];order=np.lexsort((edges[:,1],edges[:,0],ev));e=edges[order];values=ev[order];rank=np.full((n,n),-1,dtype=np.int64);rank[e[:,0],e[:,1]]=np.arange(len(e));rank[e[:,1],e[:,0]]=np.arange(len(e))
    parent=list(range(n));sizes=[1]*n;birth=np.ones(len(e),dtype=bool);h0=[]
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for k,(i,j) in enumerate(e):
        x=root(int(i));y=root(int(j))
        if x!=y:
            if sizes[x]<sizes[y]:x,y=y,x
            parent[y]=x;sizes[x]+=sizes[y];birth[k]=False;h0.append(float(values[k]))
    if len(h0)!=n-1:raise AssertionError('complete finite Rips H0 merge count changed')
    # Triangles sorted by edge filtration maximum; within equal values stable
    # lexicographic simplex order. Edges all precede triangles at equal scale.
    te=np.stack([rank[tri[:,0],tri[:,1]],rank[tri[:,0],tri[:,2]],rank[tri[:,1],tri[:,2]]],axis=1) if len(tri) else np.empty((0,3),dtype=np.int64);maxe=te.max(axis=1) if len(te) else np.empty(0,dtype=np.int64);to=np.argsort(maxe,kind='stable');pivots={};h1=[];xors=0
    for i in to:
        x,y,z=map(int,te[i]);col=(1<<x)|(1<<y)|(1<<z)
        while col:
            p=col.bit_length()-1
            if p not in pivots:break
            col^=pivots[p];xors+=1
        if col:
            p=col.bit_length()-1
            if not birth[p]:raise AssertionError('triangle paired noncycle edge')
            pivots[p]=col;death=float(values[maxe[i]]);b=float(values[p])
            if death<b:raise AssertionError('filtration order violation')
            if death>b:h1.append((b,death))
    if len(pivots)!=int(np.sum(birth)):raise AssertionError('complete Rips complex left H1 unpaired')
    h0=np.asarray(h0,dtype=np.float64);h1=np.asarray(sorted(h1),dtype=np.float64).reshape(-1,2)
    workspace=sum(x.nbytes for x in (diff,d,edges,tri,ev,order,e,values,rank,birth,te,maxe,to,h0,h1));pivotbytes=sum((x.bit_length()+7)//8 for x in pivots.values())
    return Persistence(h0,h1,n,len(e),len(tri),xors,len(pivots),workspace,pivotbytes)


def full_boundary_oracle(points):
    """Independent generic simplex boundary reduction, small clouds only."""
    a=_checked(points);n=len(a)
    if n>8:raise ValueError('small full oracle only')
    d=np.linalg.norm(a[:,None,:]-a[None,:,:],axis=2);simp=[]
    for k in (1,2,3):
        for p in itertools.combinations(range(n),k):simp.append((max((d[i,j] for i,j in itertools.combinations(p,2)),default=0.),k-1,p))
    simp.sort(key=lambda t:(t[0],t[1],t[2]));index={p:i for i,(v,k,p) in enumerate(simp)};piv={};h0=[];h1=[]
    for i,(f,dim,p) in enumerate(simp):
        col=0
        if dim>0:
            for j in range(len(p)):col^=1<<index[p[:j]+p[j+1:]]
        while col and col.bit_length()-1 in piv:col^=piv[col.bit_length()-1]
        if col:
            k=col.bit_length()-1;piv[k]=col;birth,b_dim,_=simp[k]
            if b_dim==0:h0.append(f)
            elif b_dim==1 and f>birth:h1.append((birth,f))
    return np.asarray(sorted(h0)),np.asarray(sorted(h1),dtype=np.float64).reshape(-1,2)


def signature(p,count):
    h0=p.h0;bars=p.h1;life=np.sort(bars[:,1]-bars[:,0])[::-1] if len(bars) else np.array([]);top=np.zeros(3);top[:min(3,len(life))]=life[:3]
    if count==6:return np.array([h0.mean(),h0.max(),h0.std(),top[0],top[1],life.sum()])
    if count!=14:raise ValueError('unsupported topology descriptor width')
    best=bars[int(np.argmax(bars[:,1]-bars[:,0]))] if len(bars) else (0.,0.)
    return np.r_[np.quantile(h0,[.25,.5,.75,.9]),h0.max(),h0.mean(),h0.std(),top,life.sum(),np.sum(life**2),best]


def _farthest_indices(points,n):
    """Deterministic finite point coverage, not knowledge graph search.

    Begin nearest to cloud centroid, then farthest from already selected
    points; bounded local distance updates, no interpolation or new points.
    """
    a=np.asarray(points,dtype=np.float64)
    if a.ndim!=2 or len(a)<n or not 1<=n<=MAX_POINTS or not np.isfinite(a).all():raise ValueError('invalid finite coverage selection')
    i=int(np.argmin(np.sum((a-a.mean(0))**2,axis=1)));ids=[];nearest=np.full(len(a),np.inf);used=np.zeros(len(a),dtype=bool)
    for _ in range(n):
        ids.append(i);used[i]=True;nearest=np.minimum(nearest,np.sum((a-a[i])**2,axis=1));nearest[used]=-np.inf
        i=int(np.argmax(nearest))
    return np.asarray(ids,dtype=np.int64)


def sample_raw(signal,n=CLOUD_POINTS):
    a=np.asarray(signal,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=3 or len(a)<n or not np.isfinite(a).all():raise ValueError('invalid acceleration trajectory')
    return normalize_cloud(a[_farthest_indices(a,n)])[0]


def sample_delay(magnitude,lag,n=CLOUD_POINTS):
    a=np.asarray(magnitude,dtype=np.float64)
    if a.ndim!=1 or not 1<=lag or len(a)-2*lag<n or not np.isfinite(a).all():raise ValueError('invalid explicit delay cloud')
    i=np.arange(len(a)-2*lag);cloud=np.c_[a[i],a[i+lag],a[i+2*lag]];return normalize_cloud(cloud[_farthest_indices(cloud,n)])[0]
