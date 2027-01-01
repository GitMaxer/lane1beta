"""Deterministic structural coverage at actual native width64.
No labels, no core, no hot rehash. Common-role candidate constrains all
p01/p02/p12 edges and abc context together, retaining per-table stock signs.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from .tensor_sketch import TensorSketch,_frozen

WIDTH=64
SPEC={'p01':(24,24),'p02':(24,16),'p12':(24,16),'abc':(64,16)}
NAMES=tuple(SPEC)
PAIRS=((0,1),(0,2),(1,2))
DIMS=(24,24,16)

@dataclass(frozen=True)
class Layout:
    name:str
    maps:tuple[tuple[np.ndarray,np.ndarray],...]
    shared:bool=False
    def __post_init__(self):
        maps=tuple(( _frozen(a,np.int64),_frozen(b,np.int64))for a,b in self.maps)
        if len(maps)!=4:raise ValueError('four native maps required')
        for (a,b),(p,q)in zip(maps,SPEC.values(),strict=True):
            if a.shape!=(p,)or b.shape!=(q,)or np.any((a<0)|(a>=64))or np.any((b<0)|(b>=64)):raise ValueError('exact width/dimensions')
        if self.shared:
            if not (np.array_equal(maps[0][0],maps[1][0])and np.array_equal(maps[0][1],maps[2][0])and np.array_equal(maps[1][1],maps[2][1])and np.array_equal(maps[1][1],maps[3][1])):raise ValueError('shared role maps inconsistent')
        object.__setattr__(self,'maps',maps)
    @property
    def injective(self):return all(len(np.unique(a))==len(a)and len(np.unique(b))==len(b)for a,b in self.maps)
    @property
    def pin(self):return sha256(b''.join(a.tobytes()+b.tobytes()for a,b in self.maps)).hexdigest()
    def apply_stock_signs(self,stock):
        out={}
        for name,(a,b)in zip(NAMES,self.maps,strict=True):
            old=stock[name];new=TensorSketch(a,b,old.left_sign,old.right_sign,WIDTH)
            if new.nbytes!=old.nbytes or not np.array_equal(new.left_sign,old.left_sign)or not np.array_equal(new.right_sign,old.right_sign):raise ValueError('same exact sign/storage contract')
            out[name]=new
        return out
    @classmethod
    def from_sketches(cls,name,sk):return cls(name,tuple((sk[n].left_hash,sk[n].right_hash)for n in NAMES))


def histogram(a,b):return np.bincount(((a[:,None]+b[None,:])%64).ravel(),minlength=64)

def edge_stats(a,b):
    v=histogram(a,b);mean=len(a)*len(b)/64
    return dict(left_role_occupied=len(np.unique(a)),right_role_occupied=len(np.unique(b)),coverage=int(np.count_nonzero(v)),min_bucket=int(v.min()),max_bucket=int(v.max()),mean_bucket=mean,
        cv2=float(np.mean((v-mean)**2)/mean**2),colliding_pairs=int(np.sum(v*(v-1)//2)),histogram=v.tolist())

def structural(layout):
    e={n:edge_stats(a,b)for n,(a,b)in zip(NAMES,layout.maps,strict=True)}
    return dict(layout_pin=layout.pin,shared_roles=layout.shared,injective=layout.injective,min_coverage=min(x['coverage']for x in e.values()),sum_deficits=sum(64-x['coverage']for x in e.values()),max_cv2=max(x['cv2']for x in e.values()),sum_cv2=sum(x['cv2']for x in e.values()),total_colliding_pairs=sum(x['colliding_pairs']for x in e.values()),edges=e)


def _score(arr):
    vv=[histogram(arr[i],arr[j])for i,j in PAIRS];deficits=[64-int(np.count_nonzero(v))for v in vv]
    cv=[float(np.mean((v-v.mean())**2)/v.mean()**2)for v in vv]
    return (max(deficits),sum(deficits),max(cv),sum(cv))


def shared_layout(name,arrays,abc):
    a,b,c=arrays;return Layout(name,((a,b),(a,c),(b,c),(abc,c)),shared=True)


def random_layout(seed,shared=False):
    rng=np.random.default_rng(seed)
    if shared:return shared_layout('random_shared',tuple(rng.permutation(64)[:d]for d in DIMS),rng.permutation(64))
    return Layout('random_independent',tuple((rng.permutation(64)[:p],rng.permutation(64)[:q])for p,q in SPEC.values()))


def _balanced_residue(q,rng):
    # q∈{16,24}, exactly q/8 coordinates in each residue modulo 8.
    return np.concatenate([r+8*rng.choice(8,q//8,replace=False)for r in range(8)])


def uniform_independent(seed):
    """Independent per-edge exact uniform product multiplicities.

    p24 side is union of three cosets of the size-8 subgroup (step8).
    q16/24 side has exactly q/8 entries in each residue modulo 8. Therefore
    every circular sum bin sees 3*q/8 terms. abc left permutation of64.
    This edge-wise structural ceiling does not share role IDs between edges.
    """
    rng=np.random.default_rng(seed);maps=[]
    for name,(p,q)in SPEC.items():
        if name=='abc':a=rng.permutation(64);b=rng.permutation(64)[:q]
        else:
            a=np.concatenate([r+8*np.arange(8)for r in rng.choice(8,3,replace=False)]);b=_balanced_residue(q,rng)
            a=rng.permutation(a);b=rng.permutation(b)
        maps.append((a,b))
    z=Layout('independent_uniform',tuple(maps));st=structural(z)
    if not z.injective or st['min_coverage']!=64 or st['sum_cv2']!=0:raise AssertionError('uniform construction failure')
    return z


def constrained_shared(seed,steps=1024,structured_start=False):
    """Fixed-seed deterministic joint structural hillclimb.

    All role sets stay injective. Coverage deficits dominate, then max and
    sum relative occupancy variance. No source data or signs consulted.
    Every accepted replacement preserves/improves full structural objective.
    """
    if type(steps)!=int or steps<0:raise ValueError('bounded search required')
    rng=np.random.default_rng(seed)
    if structured_start:
        a=np.concatenate([r+8*np.arange(8)for r in rng.choice(8,3,replace=False)]);b=_balanced_residue(24,rng);c=_balanced_residue(16,rng);arr=[a,b,c]
    else:arr=[rng.permutation(64)[:d]for d in DIMS]
    cur=_score(arr);initial=cur;accepted=0
    for _ in range(steps):
        k=int(rng.integers(3));i=int(rng.integers(len(arr[k])));available=np.setdiff1d(np.arange(64),arr[k],assume_unique=True)
        trial=list(arr);trial[k]=arr[k].copy();trial[k][i]=int(rng.choice(available));v=_score(trial)
        if v<cur:arr=trial;cur=v;accepted+=1
    arrays=tuple(rng.permutation(a)for a in arr);z=shared_layout('joint_constrained',arrays,rng.permutation(64));st=structural(z)
    if not z.injective or st['min_coverage']!=64:raise RuntimeError('joint search failed full coverage; refuse candidate')
    return z,dict(seed=seed,steps=steps,structured_start=structured_start,initial=list(initial),final=list(cur),accepted=accepted)
