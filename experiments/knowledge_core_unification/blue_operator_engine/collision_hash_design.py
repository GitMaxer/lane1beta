"""FIT-only collision-aware signed separable hashes for typed role pairs.
Full 64D frame: object24, relation24, context16. Concatenated three pair
sketches share a *total* 256/512 output budget. Explicit outer reference is
not a recoverable full tensor when collisions exist. No target labels.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter_ns
import numpy as np
from .tensor_sketch import TensorSketch,_frozen

DIMS=(24,24,16)
PAIRS=((0,1),(0,2),(1,2))
WIDTHS={256:(128,64,64),512:(256,128,128)}


def roles(frames):
    a=np.asarray(frames,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=64 or not np.isfinite(a).all():raise ValueError('finite n×64 source frames')
    return np.split(a,[24,48],axis=1)


def outer_blocks(frames):
    f=roles(frames)
    return tuple((f[i][:,:,None]*f[j][:,None,:]).reshape(len(f[i]),-1)for i,j in PAIRS)


def outer_full(frames):return np.concatenate(outer_blocks(frames),axis=1)


def balanced_hash(p,q,m,rng):
    # Flat mixed-radix wrap, with independent role permutations/signs.
    # Exactly floor/ceil(p*q/m) occupancy of product coordinates globally.
    return TensorSketch((rng.permutation(p)*q)%m,rng.permutation(q)%m,
        rng.choice((-1,1),p),rng.choice((-1,1),q),m)


def injective_hash(p,q,m,rng,*,balanced=False):
    """Role-injective assignment; product collisions remain possible.
    For power-of-two widths, choose relative odd stride minimizing *global*
    product occupancy pressure (no FIT exposure), then random role permutation.
    """
    if max(p,q)>m:raise ValueError('role injectivity impossible at this width')
    if balanced:
        from math import gcd
        rr=np.arange(q);score=[]
        for stride in range(1,m):
            if gcd(stride,m)!=1:continue
            ix=((np.arange(p)[:,None]*stride+rr[None,:])%m).ravel();c=np.bincount(ix,minlength=m)
            score.append((int(c@c),stride))
        stride=min(score)[1];l=(rng.permutation(p)*stride)%m;r=rng.permutation(q)
    else:l=rng.choice(m,p,replace=False);r=rng.choice(m,q,replace=False)
    return TensorSketch(l,r,rng.choice((-1,1),p),rng.choice((-1,1),q),m)

def hash_scalar(op):
    ix=((op.left_hash[:,None]+op.right_hash[None,:])%op.width).ravel()
    signs=(op.left_sign[:,None]*op.right_sign[None,:]).ravel()
    return ix,signs


def _batch(z,ix,sg,m):
    # Independent explicit outer scatter, no FFT, one row per source.
    n=len(z);offset=np.arange(n,dtype=np.int64)[:,None]*m
    return np.bincount((offset+ix[None,:]).ravel(),weights=(z*sg).ravel(),minlength=n*m).reshape(n,m)


def apply_hash(op,z):
    ix,sg=hash_scalar(op)
    return _batch(z,ix,sg,op.width)


def pressure(ix,m,mass):
    w=np.bincount(ix,weights=mass,minlength=m)
    return max(0.,float(m*(w@w-mass@mass)))


def occupancy(op):
    ix,_=hash_scalar(op);c=np.bincount(ix,minlength=op.width);p=int(len(ix))
    return dict(product_coordinates=p,buckets=op.width,role_left_unique=int(len(np.unique(op.left_hash))),role_right_unique=int(len(np.unique(op.right_hash))),occupied=int(np.count_nonzero(c)),singleton=int(np.count_nonzero(c==1)),max_bucket=int(c.max()),colliding_coordinate_pairs=int(np.sum(c*(c-1)//2)),global_pressure=pressure(ix,op.width,np.full(p,1/p)))


def optimize(z,p,q,m,seed,*,objective='support',steps=192,restarts=2,injective=False):
    """Deterministic FIT-only unlabeled optimization. No CAL/HELD in API.

    Weighted co-mass pressure penalizes colliding frequently active product
    coordinates, plus uniform mass floor to protect unobserved coordinates.
    Covariance objective adds actual FIT Gram distortion including signs.
    Greedy local role hash swaps/jumps/sign flips, frozen result.
    """
    z=np.asarray(z,dtype=np.float64)
    if z.ndim!=2 or z.shape[1]!=p*q or len(z)<2 or not np.isfinite(z).all()or objective not in ('support','covariance'):
        raise ValueError('valid FIT explicit product observations')
    if type(steps)!=int or steps<0 or type(restarts)!=int or restarts<1:raise ValueError('bounded search required')
    if type(injective)!=bool or (injective and max(p,q)>m):raise ValueError('role-injective width required')
    rng=np.random.default_rng(seed);uni=np.full(p*q,1/(p*q));mass=np.mean(z*z,axis=0);mass=mass/mass.sum()if mass.sum()>0 else uni.copy()
    mass=.85*mass+.15*uni;k=z@z.T;den=max(float(np.sum(k*k)),1e-30)
    def score(l,r,s,t):
        ix=((l[:,None]+r[None,:])%m).ravel();sg=(s[:,None]*t[None,:]).ravel();weighted=pressure(ix,m,mass);u=pressure(ix,m,uni)
        gram=None
        if objective=='covariance':
            v=_batch(z,ix,sg,m);gram=float(np.sum((v@v.T-k)**2)/den);value=gram+.08*weighted+.02*u
        else:value=weighted+.15*u
        return value,weighted,u,gram
    best=None;trials=[];start=perf_counter_ns()
    for run in range(restarts):
        init=injective_hash(p,q,m,rng,balanced=run%2==0)if injective else (balanced_hash(p,q,m,rng)if run%2==0 else TensorSketch.create(p,q,m,int(rng.integers(2**31))))
        l=init.left_hash.copy();r=init.right_hash.copy();s=init.left_sign.copy();t=init.right_sign.copy();cur=score(l,r,s,t);initial=cur;accepted=0
        for i in range(steps):
            a,b,c,d=(v.copy()for v in (l,r,s,t));side=int(rng.integers(2));h=a if side==0 else b;sign=c if side==0 else d
            move=int(rng.integers(3 if objective=='covariance'else 2));j=int(rng.integers(len(h)))
            if move==0:
                k0=int(rng.integers(len(h)));h[j],h[k0]=h[k0],h[j]
            elif move==1:
                if injective:
                    available=np.setdiff1d(np.arange(m),h,assume_unique=True)
                    if len(available):h[j]=int(rng.choice(available))
                else:h[j]=int(rng.integers(m))
            else:sign[j]=-sign[j]
            val=score(a,b,c,d)
            if val[0]<cur[0]-1e-14:l,r,s,t,cur=a,b,c,d,val;accepted+=1
        op=TensorSketch(l,r,s,t,m);trials.append(dict(initial=initial,final=cur,accepted=accepted))
        if best is None or cur[0]<best[0][0]:best=(cur,op)
    return best[1],dict(objective=objective,role_injective=injective,fit_n=len(z),steps=steps,restarts=restarts,fit_elapsed_ns=perf_counter_ns()-start,best=best[0],trials=trials,occupancy=occupancy(best[1]))


@dataclass(frozen=True)
class PairProjector:
    """One fixed pair projection; exact output budget. No model mutation."""
    name:str
    input_dims:tuple[int,int]
    width:int
    hashes:tuple[TensorSketch,...]=()
    matrix:np.ndarray|None=None
    coordinates:np.ndarray|None=None
    scale:float=1.
    def __post_init__(self):
        p,q=self.input_dims;m=self.width
        if min(p,q,m)<1 or not np.isfinite(self.scale)or self.scale<=0:raise ValueError('valid projector geometry')
        h=tuple(self.hashes);object.__setattr__(self,'hashes',h)
        choices=int(bool(h))+int(self.matrix is not None)+int(self.coordinates is not None)
        if choices!=1:raise ValueError('exactly one projection representation')
        if h:
            if any((len(x.left_hash),len(x.right_hash))!=(p,q)for x in h)or sum(x.width for x in h)!=m:raise ValueError('hash width/dims')
        if self.matrix is not None:
            a=np.asarray(self.matrix,dtype=np.float64)
            if a.shape!=(p*q,m)or not np.isfinite(a).all():raise ValueError('matrix dimensions')
            object.__setattr__(self,'matrix',_frozen(a,np.float64))
        if self.coordinates is not None:
            a=np.asarray(self.coordinates)
            if a.shape!=(m,)or a.dtype.kind not in 'iu' or len(set(a.tolist()))!=m or np.any((a<0)|(a>=p*q)):raise ValueError('unique selected product coordinates')
            object.__setattr__(self,'coordinates',_frozen(a,np.int32))
    def apply(self,z):
        z=np.asarray(z,dtype=np.float64)
        if z.ndim!=2 or z.shape[1]!=self.input_dims[0]*self.input_dims[1]:raise ValueError('product dimensions')
        if self.hashes:return np.concatenate([apply_hash(h,z)for h in self.hashes],axis=1)*self.scale
        if self.matrix is not None:return (z@self.matrix)*self.scale
        return z[:,self.coordinates]*self.scale
    @property
    def nbytes(self):return sum(h.nbytes for h in self.hashes)+(self.matrix.nbytes if self.matrix is not None else 0)+(self.coordinates.nbytes if self.coordinates is not None else 0)+8
    @property
    def pin(self):
        h=sha256(repr((self.name,self.input_dims,self.width,self.scale)).encode())
        for a in self.hashes:
            for v in (a.left_hash,a.right_hash,a.left_sign,a.right_sign):h.update(v.tobytes())
        if self.matrix is not None:h.update(self.matrix.tobytes())
        if self.coordinates is not None:h.update(self.coordinates.tobytes())
        return h.hexdigest()
    def cost(self,z):
        p,q=self.input_dims
        full=len(z)*p*q
        if self.hashes:return dict(bulk_outer_products=full,bulk_scatter_terms=full*len(self.hashes),ideal_direct_active_pairs=int(np.count_nonzero(z))*len(self.hashes),dense_macs=0,coordinate_gather_terms=0)
        if self.matrix is not None:return dict(bulk_outer_products=full,bulk_scatter_terms=0,ideal_direct_active_pairs=0,dense_macs=full*self.width,coordinate_gather_terms=0)
        return dict(bulk_outer_products=full,bulk_scatter_terms=0,ideal_direct_active_pairs=0,dense_macs=0,coordinate_gather_terms=len(z)*self.width)

@dataclass(frozen=True)
class TypedHash:
    name:str
    projectors:tuple[PairProjector,...]
    def __post_init__(self):
        ps=tuple(self.projectors)
        if len(ps)!=3 or any(p.input_dims!=(DIMS[i],DIMS[j])for p,(i,j)in zip(ps,PAIRS,strict=True)):raise ValueError('exact three typed role pairs')
        object.__setattr__(self,'projectors',ps)
    @property
    def width(self):return sum(p.width for p in self.projectors)
    @property
    def nbytes(self):return sum(p.nbytes for p in self.projectors)
    @property
    def pin(self):return sha256(''.join(p.pin for p in self.projectors).encode()).hexdigest()
    def encode(self,frames):return np.concatenate([p.apply(z)for p,z in zip(self.projectors,outer_blocks(frames),strict=True)],axis=1)
    def cost(self,frames):
        rows=[p.cost(z)for p,z in zip(self.projectors,outer_blocks(frames),strict=True)]
        return {k:sum(r[k]for r in rows)for k in rows[0]}


def make_candidate(name,fit,widths,seed,*,steps=192,restarts=2):
    rng=np.random.default_rng(seed);blocks=outer_blocks(fit);ps=[];meta=[]
    for i,((a,b),m,z)in enumerate(zip(PAIRS,widths,blocks,strict=True)):
        p,q=DIMS[a],DIMS[b];d=p*q;s=int(rng.integers(2**31));scale=1.
        if name in ('random','balanced'):
            h=TensorSketch.create(p,q,m,s)if name=='random'else balanced_hash(p,q,m,np.random.default_rng(s));proj=PairProjector(name,(p,q),m,hashes=(h,));meta.append(occupancy(h))
        elif name in ('injective_random','injective_balanced'):
            h=injective_hash(p,q,m,np.random.default_rng(s),balanced=name=='injective_balanced');proj=PairProjector(name,(p,q),m,hashes=(h,));meta.append(occupancy(h))
        elif name in ('support','covariance','support_injective','covariance_injective'):
            h,info=optimize(z,p,q,m,s,objective=name.split('_')[0],steps=steps,restarts=restarts,injective=name.endswith('_injective'));proj=PairProjector(name,(p,q),m,hashes=(h,));meta.append(info)
        elif name in ('multi2','multi4'):
            n=int(name[-1]);hs=tuple(TensorSketch.create(p,q,m//n,s+j*97)for j in range(n));proj=PairProjector(name,(p,q),m,hashes=hs,scale=1/np.sqrt(n));meta.append([occupancy(h)for h in hs])
        elif name=='orthogonal':
            mat=np.linalg.qr(np.random.default_rng(s).normal(size=(d,m)),mode='reduced')[0];proj=PairProjector(name,(p,q),m,matrix=mat,scale=np.sqrt(d/m));meta.append({})
        elif name=='pca':
            _,sv,vt=np.linalg.svd(z,full_matrices=False);rank=int(np.sum(sv>max(sv[0]if len(sv)else 0.,1e-30)*1e-12));n=min(rank,m);basis=vt[:n].T
            if n<m:
                extra=np.random.default_rng(s).normal(size=(d,m-n));extra-=basis@(basis.T@extra);extra=np.linalg.qr(extra,mode='reduced')[0];basis=np.c_[basis,extra]
            proj=PairProjector(name,(p,q),m,matrix=basis);meta.append(dict(fit_rank=rank))
        elif name=='flat_top':
            mass=np.mean(z*z,axis=0);idx=np.argsort(-mass,kind='stable')[:m];e=float(np.sum(mass[idx]));scale=np.sqrt(float(mass.sum())/e)if e>0 else 1.
            proj=PairProjector(name,(p,q),m,coordinates=idx,scale=scale);meta.append(dict(fit_energy_fraction=e/max(float(mass.sum()),1e-30)))
        else:raise ValueError('unknown candidate')
        ps.append(proj)
    return TypedHash(name,tuple(ps)),meta


@dataclass(frozen=True)
class ReserveGeneration:
    """Append-only residual coordinates, frozen base and evidence support.

    New residual slot must have been identically zero over every admitted
    old product field (boolean union). Guarantees old observed frames only,
    *not* every future recombination or paraphrase. No source-specific lookup.
    New generation retains unchanged base and prefix of reserve coordinates;
    capacity fixed, refusal if safe nonzero coordinates absent. Safe coordinates
    are relocated from the old bucket contribution to their reserved exact
    slot, not duplicated: only a previously zero product is moved.
    """
    base:TypedHash
    total_width:int
    reserve_caps:tuple[int,int,int]
    indices:tuple[np.ndarray,...]
    admitted_support:tuple[np.ndarray,...]
    serial:int=0
    def __post_init__(self):
        caps=tuple(self.reserve_caps);idx=tuple(tuple(int(v)for v in seq)for seq in self.indices)
        if len(caps)!=3 or len(idx)!=3 or any(len(x)>c or len(set(x))!=len(x)for x,c in zip(idx,caps))or self.base.width+sum(caps)!=self.total_width or any(len(p.hashes)!=1 for p in self.base.projectors):raise ValueError('fixed reserve geometry over one hash per pair')
        if len(self.admitted_support)!=3:raise ValueError('exact support union per role pair')
        sup=[]
        for p,a,x in zip(self.base.projectors,self.admitted_support,idx,strict=True):
            d=p.input_dims[0]*p.input_dims[1];b=np.asarray(a,dtype=bool)
            if b.shape!=(d,)or any(j<0 or j>=d for j in x):raise ValueError('valid reserved coordinate/support')
            sup.append(_frozen(b,np.bool_))
        object.__setattr__(self,'reserve_caps',caps);object.__setattr__(self,'indices',tuple(_frozen(x,np.int32)for x in idx));object.__setattr__(self,'admitted_support',tuple(sup))
    @classmethod
    def initial(cls,base,total,caps,old):
        z=outer_blocks(old);return cls(base,total,tuple(caps),((),(),()),tuple(np.any(a!=0,axis=0)for a in z))
    def encode(self,frames):
        blocks=outer_blocks(frames);main=[];reserve=[]
        for projector,z,cap,idx in zip(self.base.projectors,blocks,self.reserve_caps,self.indices,strict=True):
            a=np.zeros((len(z),cap))
            if len(idx):
                v=z[:,idx];a[:,:len(idx)]=np.where(v==0,0.,v)
                base_z=z.copy();base_z[:,idx]=0.;main.append(projector.apply(base_z))
            else:main.append(projector.apply(z))
            reserve.append(a)
        return np.concatenate(main+reserve,axis=1)
    def append(self,new_observed):
        z=outer_blocks(new_observed);new=[];added=[];unions=[]
        for p,a,idx,cap in zip(z,self.admitted_support,self.indices,self.reserve_caps,strict=True):
            mass=np.mean(p*p,axis=0);safe=(~a)&(mass>0);safe[idx]=False
            choices=np.flatnonzero(safe);choices=choices[np.argsort(-mass[choices],kind='stable')[:cap-len(idx)]];chosen=tuple(map(int,choices));added.append(chosen);new.append(tuple(map(int,idx))+chosen);unions.append(a|np.any(p!=0,axis=0))
        # Admission support grows even on refusal; immutable new metadata.
        return ReserveGeneration(self.base,self.total_width,self.reserve_caps,tuple(new),tuple(unions),self.serial+int(any(added))),tuple(added)
    @property
    def width(self):return self.total_width
    @property
    def nbytes(self):return self.base.nbytes+sum(a.nbytes for a in self.admitted_support)+sum(x.nbytes for x in self.indices)
    @property
    def pin(self):
        h=sha256((self.base.pin+repr((self.total_width,self.reserve_caps,self.serial))).encode())
        for a in self.indices:h.update(a.tobytes())
        for a in self.admitted_support:h.update(a.tobytes())
        return h.hexdigest()
