"""Typed 64-axis microzones with nested category-local 256/512D payloads.

Every known facet has one of 64 ordinal levels, a simplex occupancy and a
reliability estimate (not evidence). Unknown is separately represented.
The current HMCE label order is part of the schema, not learned or rotated.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import numpy as np
from ..schema import LABELS, INDEX
from ...microfield.geometry import Microfield

D = 64
LEVELS = 64
if len(LABELS) != D:
    raise RuntimeError('HMCE category schema changed')
SCHEMA = hashlib.sha256('\n'.join(LABELS).encode()).hexdigest()


def frozen(a, dtype):
    a = np.ascontiguousarray(a, dtype=dtype)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def mask64(a):
    a = np.asarray(a)
    if a.shape != (D,) or a.dtype != np.bool_:
        raise ValueError('64 boolean category mask required')
    return a


def real(a, shape):
    a = np.asarray(a)
    if a.shape != shape or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError(f'finite real array with shape {shape} required')
    return a.astype(np.float64)


@dataclass(frozen=True)
class Geometry:
    vertices: int = 3
    topology: str = 'simplex'

    def __post_init__(self):
        if type(self.vertices) is not int or self.vertices not in (3, 5, 7):
            raise ValueError('supported simplex sizes: 3, 5, 7')
        if self.topology not in ('simplex', 'ordinal', 'regional'):
            raise ValueError('unsupported topology')

    @property
    def key(self):
        return f'hmce2-vsa2-v1:{SCHEMA}:{self.vertices}:{self.topology}'

    @property
    def anchor_positions(self):
        return np.linspace(-1., 1., self.vertices)


@lru_cache(maxsize=9)
def basis(spec):
    """Orthonormal contrast basis plus invertible topology-dependent scales.

    Simplex: Helmert contrasts. Ordinal: coarse-to-fine cosine contrasts.
    Regional: coarse-to-fine contiguous partition contrasts. With all
    contrasts, each basis exactly describes the simplex (up to float error).
    Geometry changes the metric, not the underlying occupancy.
    """
    k = spec.vertices
    if spec.topology == 'simplex':
        b = np.zeros((k, k-1))
        for j in range(1, k):
            b[:j, j-1] = 1 / np.sqrt(j*(j+1))
            b[j, j-1] = -j / np.sqrt(j*(j+1))
        s = np.ones(k-1)
    elif spec.topology == 'ordinal':
        t = np.arange(k)[:,None]+.5
        f = np.arange(1,k)[None,:]
        b = np.sqrt(2/k)*np.cos(np.pi*t*f/k)
        s = 1/np.sqrt(np.arange(1,k))
    else:
        cols, depths, queue = [], [], [(0,k,0)]
        while queue:
            lo,hi,depth = queue.pop(0)
            if hi-lo < 2:
                continue
            mid = (lo+hi)//2
            a,c = mid-lo, hi-mid
            v = np.zeros(k)
            v[lo:mid] = np.sqrt(c/(a*(a+c)))
            v[mid:hi] = -np.sqrt(a/(c*(a+c)))
            cols.append(v); depths.append(depth)
            queue.extend(((lo,mid,depth+1),(mid,hi,depth+1)))
        b = np.stack(cols, axis=1)
        s = 1/np.sqrt(1+np.asarray(depths))
    return frozen(b,np.float64), frozen(s,np.float64)


def _project_simplex(w):
    """Euclidean simplex projection, including compressed negative weights."""
    u = np.sort(w,axis=1)[:,::-1]
    css = np.cumsum(u,axis=1)-1.
    ranks = np.arange(1,w.shape[1]+1)
    rho = np.maximum(1,(u-css/ranks>0).sum(axis=1))-1
    theta = css[np.arange(len(w)),rho]/(rho+1)
    return np.maximum(w-theta[:,None],0.)


@dataclass(frozen=True, eq=False)
class Typed64:
    spec: Geometry
    level: np.ndarray
    occupancy: np.ndarray
    reliability: np.ndarray
    known: np.ndarray

    def __post_init__(self):
        if type(self.spec) is not Geometry:
            raise TypeError('exact geometry specification required')
        k = mask64(self.known)
        l = np.asarray(self.level)
        if l.shape != (D,) or l.dtype.kind not in 'iu' or np.any(l[k]>63) or np.any(l[k]<0) or np.any(l[~k]!=-1):
            raise ValueError('known levels in [0,63]; unknown level is -1')
        w = real(self.occupancy,(D,self.spec.vertices))
        r = real(self.reliability,(D,))
        if np.any(w<0) or np.any(w>1) or not np.allclose(w[k].sum(1),1.,rtol=0,atol=1e-10):
            raise ValueError('known occupancy must be a simplex distribution')
        if np.any(r<0) or np.any(r>1) or np.any(w[~k]!=0) or np.any(r[~k]!=0):
            raise ValueError('invalid reliability or hidden unknown payload')
        object.__setattr__(self,'level',frozen(l,np.int16))
        object.__setattr__(self,'occupancy',frozen(w,np.float64))
        object.__setattr__(self,'reliability',frozen(r,np.float64))
        object.__setattr__(self,'known',frozen(k,np.bool_))

    @classmethod
    def from_microfield(cls, field, levels, reliability, *, topology='simplex'):
        """Accept real SYNARCH ternary geometry; levels are caller observations.

        Require matching keys, never derive ordinal levels from category status.
        A Microfield does not itself carry an ordinal level or reliability.
        """
        if type(field) is not Microfield:
            raise TypeError('exact SYNARCH Microfield required')
        names = {name for name in LABELS if field.known[INDEX[name]]}
        if set(levels)!=names or set(reliability)!=names:
            raise ValueError('levels and reliability must exactly cover observed facets')
        l = np.full(D,-1,dtype=np.int16); w = np.zeros((D,3)); r=np.zeros(D)
        for name in names:
            i=INDEX[name]; value=levels[name]
            if type(value) is not int or not 0<=value<64:
                raise ValueError('level must be an explicit integer in [0,63]')
            l[i]=value; w[i]=field.weights(name); r[i]=reliability[name]
        return cls(Geometry(3,topology),l,w,r,field.known)

    def cue64(self):
        """Lossy signed navigation cue, not a reconstruction or identity key."""
        return frozen(self.occupancy @ self.spec.anchor_positions,np.float32), self.known

    def microfield(self):
        if self.spec.vertices != 3:
            raise ValueError('non-triadic occupancy has no lossless SYNARCH bridge')
        return Microfield.from_weights({n: tuple(self.occupancy[i]) for i,n in enumerate(LABELS) if self.known[i]})


@dataclass(frozen=True, eq=False)
class Projection:
    spec: Geometry
    width: int
    blocks: np.ndarray
    known: np.ndarray

    def __post_init__(self):
        if type(self.spec) is not Geometry or type(self.width) is not int or self.width not in (256,512):
            raise ValueError('specified geometry and exactly 256/512D required')
        k=mask64(self.known); b=real(self.blocks,(D,self.width//D))
        n=min(self.spec.vertices-1,b.shape[1]-2)
        if np.any(b[~k]!=0) or np.any(b[k,:2]<0) or np.any(b[k,:2]>1) or np.any(b[:,2+n:]!=0):
            raise ValueError('invalid metadata, unknown or reserved slots')
        if not np.allclose(b[k,0]*63,np.round(b[k,0]*63),rtol=0,atol=5e-6):
            raise ValueError('ordinal level is not on the 64-level lattice')
        # Orthonormal contrasts of a probability simplex have magnitude <= 1.
        if np.any(np.abs(b[:,2:2+n])>1+1e-6):
            raise ValueError('contrast exceeds simplex bound')
        if n==self.spec.vertices-1:
            contrasts,scales=basis(self.spec)
            implied=1./self.spec.vertices+(b[k,2:2+n]/scales)@contrasts.T
            if np.any(implied < -2e-6) or np.any(implied > 1+2e-6):
                raise ValueError('complete projection implies invalid simplex occupancy')
        object.__setattr__(self,'known',frozen(k,np.bool_))
        object.__setattr__(self,'blocks',frozen(b,np.float32))

    @property
    def vector(self):
        return self.blocks.reshape(-1)

    @property
    def exact_basis(self):
        return self.blocks.shape[1]-2 >= self.spec.vertices-1

    def narrow(self):
        """Per-category prefix, not first 256 elements of the flat 512D vector."""
        return Projection(self.spec,256,self.blocks[:,:4],self.known)

    def payload(self):
        """Versioned schema and width must travel separately, not implicit."""
        return self.blocks.astype('<f4',copy=False).tobytes()+np.packbits(self.known,bitorder='little').tobytes()

    @classmethod
    def from_payload(cls,spec,width,payload):
        if type(width) is not int or width not in (256,512) or type(payload) is not bytes or len(payload)!=4*width+8:
            raise ValueError('unexpected projection payload length')
        return cls(spec,width,np.frombuffer(payload[:-8],dtype='<f4').reshape(D,width//D),
                   np.unpackbits(np.frombuffer(payload[-8:],dtype=np.uint8),bitorder='little').astype(bool))


def encode(matrix,width):
    if type(matrix) is not Typed64 or type(width) is not int or width not in (256,512):
        raise ValueError('exact typed matrix and 256/512D required')
    b,s=basis(matrix.spec); k=matrix.known
    blocks=np.zeros((D,width//D)); n=min(b.shape[1],blocks.shape[1]-2)
    blocks[k,0]=matrix.level[k]/63.; blocks[k,1]=matrix.reliability[k]
    blocks[k,2:2+n]=(matrix.occupancy[k]@b[:,:n])*s[:n]
    return Projection(matrix.spec,width,blocks,k)


def decode(proj):
    """Decode an approximation iff the selected contrast basis is incomplete.

    No decoded or inferred occupancy is source-authoritative; callers retain
    the projection's exact_basis status. 512D cannot manufacture new evidence.
    """
    if type(proj) is not Projection:
        raise TypeError('specified projection required')
    b,s=basis(proj.spec); k=proj.known; n=min(b.shape[1],proj.blocks.shape[1]-2)
    l=np.full(D,-1,dtype=np.int16); l[k]=np.round(proj.blocks[k,0]*63).astype(np.int16)
    r=np.zeros(D); r[k]=proj.blocks[k,1]
    w=np.zeros((D,proj.spec.vertices))
    if k.any():
        w[k]=_project_simplex(1./proj.spec.vertices+(proj.blocks[k,2:2+n]/s[:n])@b[:,:n].T)
    return Typed64(proj.spec,l,w,r,k)


def rebin(matrix,target):
    """Explicit lossy ordered-region coarsening for matched-source experiments.

    Linear mass transport to consecutive target anchors preserves expected
    polarity and level. It does not interpret new semantic categories, and
    cannot be inverted to reconstruct a richer source distribution.
    """
    if type(matrix) is not Typed64 or type(target) is not Geometry or target.vertices>matrix.spec.vertices:
        raise ValueError('coarsening requires a compatible no-larger geometry')
    t=(matrix.spec.anchor_positions+1.)*(target.vertices-1)/2
    lo=np.floor(t+1e-12).astype(int); hi=np.minimum(lo+1,target.vertices-1)
    frac=np.clip(t-lo,0,1); transport=np.zeros((matrix.spec.vertices,target.vertices))
    for i,(l,h,f) in enumerate(zip(lo,hi,frac)):
        transport[i,l]+=1-f;transport[i,h]+=f
    w=matrix.occupancy@transport
    w=np.clip(w,0,1); k=matrix.known
    w[k]/=w[k].sum(1,keepdims=True)
    return Typed64(target,matrix.level,w,matrix.reliability,k)
