"""Actual HKB frozen learned laws on a centered distributed state.

Each learned whole-triad permutation induces a 2D orthogonal transform on
the simplex tangent space. Lift those local operators into the shared
Walsh basis and compose on the dense state, without selecting intermediate
vertices. Mask follows the same learned facet map: known centroid != unknown.
No native physiology, no generated write and no factual promotion.
"""
from functools import lru_cache
import numpy as np
from ..hkb.contract import Query,LABELS,require,name
from ..hkb.joint import factual
from ..hkb.superposition import address,basis
from ..hkb.trajectory import Program,Trajectory,condition
from ..hkb.relations import MAX_DEPTH
from .memory import TangentMemory,_T,_CENTER,agrees_with_witness

_T2=_T[:3,:2]
@lru_cache(maxsize=2)
def tangent_basis(width):
    # 128 orthonormal oriented columns in a common full-width code space.
    h=(basis(width)[:,:192].reshape(width,64,3) @ _T2).reshape(width,128)
    return np.frombuffer(h.tobytes(),dtype=np.float64).reshape(width,128)

def lift(field,width):
    coords=np.zeros(128)
    for i,_,p in field.rows:
        coords[2*i:2*i+2]=np.asarray(p) @ _T2
    return tangent_basis(width)@coords,field.mask

@lru_cache(maxsize=256)
def compile_law(source,destination,width):
    require(len(source)==len(destination) and len(source)%3==0 and len(source)>0,"whole triads")
    groups=[]
    for src,dst in zip(np.asarray(source).reshape(-1,3),np.asarray(destination).reshape(-1,3),strict=True):
        require(np.array_equal(src%3,np.arange(3)) and len(set(dst//3))==1 and len(set(dst%3))==3,"triad law")
        i=int(src[0]//3);j=int(dst[0]//3)
        p=np.zeros((3,3));p[dst%3,np.arange(3)]=1
        q=_T2.T@p@_T2
        require(np.max(np.abs(q.T@q-np.eye(2)))<1e-12,"nonorthogonal law")
        groups.append((i,j,tuple(map(float,q.ravel()))))
    require(len({i for i,_,_ in groups})==len(groups) and len({j for _,j,_ in groups})==len(groups),"nonbijective")
    return tuple(groups)

def step(z,mask,law,width,inverse=False):
    maps=compile_law(law.source,law.destination,width)
    if inverse:maps=tuple((j,i,tuple(np.reshape(q,(2,2)).T.ravel())) for i,j,q in maps)
    srcmask=sum(1<<i for i,_,_ in maps)
    if mask & ~srcmask:return None
    h=tangent_basis(width);x=h.T@z
    if np.max(np.abs(h@x-z))>1e-10:return None
    for i in range(64):
        if not (mask>>i)&1 and np.max(np.abs(x[2*i:2*i+2]))>1e-10:return None
    new=np.zeros(128);newmask=0
    for i,j,q in maps:
        if (mask>>i)&1:
            new[2*j:2*j+2]=np.reshape(q,(2,2))@x[2*i:2*i+2]
            newmask|=1<<j
    return h@new,newmask

def components(z,mask):
    h=tangent_basis(len(z));x=h.T@z;result=[]
    require(np.max(np.abs(h@x-z))<1e-10,"off tangent basis")
    for i in range(64):
        p=x[2*i:2*i+2]@_T2.T+_CENTER[:3]
        if (mask>>i)&1:
            require(min(p)>=-1e-8 and abs(p.sum()-1)<1e-8,"trajectory off simplex")
            p=np.maximum(p,0)
            result.append((LABELS[i],tuple(map(float,p/p.sum()))))
        else:
            require(np.max(np.abs(x[2*i:2*i+2]))<1e-10,"unknown carries content")
    return tuple(result)

def travel(memory,program,packet,path,*,inverse=False):
    from .orthogonal import OrthoMemory
    from .manifold import ManifoldMemory
    from .lazy_restriction import LazyRestrictionMemory
    require(type(memory) in (TangentMemory,OrthoMemory,ManifoldMemory,LazyRestrictionMemory) and type(program)is Program,"typed memory/program")
    require(type(path)is tuple and 1<=len(path)<=MAX_DEPTH and all(name(p) for p in path)
            and type(inverse)is bool,"ordered relation program")
    q=Query.parse(packet)
    require(q.levels is not None and len(q.orientations)==1,"one v2 orientation")
    facts=factual(memory.owner,q)
    def finish(status,**kw):
        return Trajectory(status,q,facts,memory.generation,program.digest,path,inverse,**kw)
    if not memory.current() or not program.current():return finish("stale")
    if facts.evidence.status!="observed":return finish(facts.evidence.status)
    if address(q)[:3]!=program.location:return finish("wrong_context")
    if set(facts.evidence.groups).intersection(program.groups):return finish("group_overlap")
    if facts.conflict_mask or facts.insufficient_mask:return finish("disputed_field")
    if facts.micro_mask!=facts.paired.mask or not facts.paired.rows:return finish("incomplete_field")
    status,field=memory.recover(address(q))
    if field is None:return finish(status)
    if not agrees_with_witness(field,facts.paired):return finish("interference")
    start=condition(field,q)
    if start is None:return finish("incompatible_cue")
    z,mask=lift(start,memory.width);laws={law.name:law for law in program.laws}
    for n,op in enumerate(reversed(path) if inverse else path,1):
        if op not in laws:return finish("unknown_relation",failed_step=n)
        r=step(z,mask,laws[op],memory.width,inverse)
        if r is None:return finish("unsupported",failed_step=n)
        z,mask=r
    if not memory.current() or not memory.content_current() or not program.current():return finish("stale")
    return finish("inferred",recovered=field,inferred=components(z,mask))
