"""Affine image of explicit G73 dyadic triangle cells, candidate bounds only.

Each source facet is an actual coded triangle (or same-bit rectangle).
Affine images are exact Minkowski sums; directional support separates over
source facets. A common source cell is shared when transporting to multiple
charts, never duplicated as independent uncertainty. Bounds enclose the
fitted map output, NOT unmeasured target truth or learned-map residual.
"""
from __future__ import annotations
from dataclasses import dataclass,field
from fractions import Fraction
import numpy as np
from .cross_space import _SIMPLEX
from ..goa_orange_integration.triangular_facet_geometry import TriangleEnvelope,triangular_envelope


def _box_vertices(lo,hi,idx,n):
    width=(hi-lo)/n
    # Outward rounding for domain interpolation. A single nextafter can
    # be insufficient when lo+idx*width cancels near zero. This also covers
    # a floor rounding at an exact shared cell boundary.
    pad=16*np.finfo(float).eps*np.maximum(1.,np.abs(lo)+np.abs(hi))
    a=np.nextafter(lo+idx*width-pad,-np.inf);b=np.nextafter(lo+(idx+1)*width+pad,np.inf)
    return np.stack((a,np.column_stack((a[:,0],b[:,1])),np.column_stack((b[:,0],a[:,1])),b),axis=1)

@dataclass(frozen=True,eq=False)
class SourceCell:
    source_key:str
    method:str
    depths:tuple[int,...]
    codes:tuple
    vertices:np.ndarray
    logical_bits:int
    domain:tuple[np.ndarray,np.ndarray]|None=None
    execution_permitted:bool=field(default=False,init=False)

    def __post_init__(self):
        v=np.asarray(self.vertices,dtype='<f8');f=len(self.depths)
        if type(self.source_key)is not str or not self.source_key or self.method not in ('triangle','box','fit_box')or not 1<=f<=64 or len(self.codes)!=f or v.shape!=(f,3 if self.method=='triangle'else 4,2)or not np.isfinite(v).all()or (np.abs(v)>1e12).any()or any(type(k)is not int or not 0<=k<=16 for k in self.depths)or self.logical_bits!=2*sum(self.depths):raise ValueError('bounded explicit source cell')
        if self.method=='triangle':
            if self.domain is not None or not np.array_equal(v,TriangleEnvelope(self.depths,self.codes).vertices@_SIMPLEX):raise ValueError('exact G73 code/vertex association')
        else:
            if self.domain is None or len(self.domain)!=2:raise ValueError('explicit box domain')
            lo,hi=(np.asarray(a,dtype='<f8')for a in self.domain);idx=np.asarray(self.codes);n=np.asarray([1<<k for k in self.depths])[:,None]
            if lo.shape!=(f,2)or hi.shape!=lo.shape or not np.isfinite(lo).all()or not np.isfinite(hi).all()or np.any(hi<=lo)or idx.shape!=(f,2)or idx.dtype.kind not in 'iu' or np.any(idx<0)or np.any(idx>=n):raise ValueError('exact box code/domain')
            expected=_box_vertices(lo,hi,idx,n)
            if not np.array_equal(v,expected):raise ValueError('exact box code/vertex association')
            object.__setattr__(self,'domain',tuple(np.frombuffer(x.tobytes(),dtype='<f8').reshape(x.shape)for x in (lo,hi)))
        object.__setattr__(self,'vertices',np.frombuffer(v.tobytes(),dtype='<f8').reshape(v.shape))
    @property
    def coordinate_bytes(self):return self.vertices.nbytes


def triangle_cell(envelope,source_key):
    if type(envelope)is not TriangleEnvelope:raise ValueError('exact G73 envelope')
    return SourceCell(source_key,'triangle',envelope.depths,tuple(envelope.codes),envelope.vertices@_SIMPLEX,envelope.logical_bits)


def simplex_box(facets):
    v=np.eye(3)@_SIMPLEX
    return np.tile(v.min(0),(facets,1)),np.tile(v.max(0),(facets,1))


def box_cell(x,depths,domain_lo,domain_hi,source_key,*,method='box'):
    x=np.asarray(x,float);lo=np.asarray(domain_lo,float);hi=np.asarray(domain_hi,float);depths=tuple(depths);f=len(depths)
    if x.shape!=(f,2)or lo.shape!=x.shape or hi.shape!=x.shape or not np.isfinite(x).all()or not np.isfinite(lo).all()or not np.isfinite(hi).all()or np.any(hi<=lo)or any(type(k)is not int or not 0<=k<=16 for k in depths):raise ValueError('explicit box source domain')
    if np.any(x<lo)or np.any(x>hi):return None # never clip an out-of-domain observed coordinate
    n=np.asarray([1<<k for k in depths])[:,None];idx=np.minimum(n-1,np.maximum(0,np.floor((x-lo)/(hi-lo)*n).astype(np.int64)));vertices=_box_vertices(lo,hi,idx,n)
    if np.any(x<vertices.min(1))or np.any(x>vertices.max(1)):raise ArithmeticError("box interpolation failed containment")
    return SourceCell(source_key,method,depths,tuple(tuple(map(int,z))for z in idx),vertices,2*sum(depths),(lo,hi))

@dataclass(frozen=True,eq=False)
class AffineImage:
    source:SourceCell
    matrix:np.ndarray
    translation:np.ndarray
    execution_permitted:bool=field(default=False,init=False)

    def __post_init__(self):
        if type(self.source)is not SourceCell:raise ValueError('explicit source cell')
        M,t=np.asarray(self.matrix,dtype='<f8'),np.asarray(self.translation,dtype='<f8');d=2*len(self.source.depths)
        if M.ndim!=2 or M.shape[0]!=d or not 1<=M.shape[1]<=128 or t.shape!=(M.shape[1],)or not np.isfinite(M).all()or not np.isfinite(t).all()or max(np.max(np.abs(M)),np.max(np.abs(t)))>1e12:raise ValueError('bounded explicit affine image')
        for k,v in (('matrix',M),('translation',t)):object.__setattr__(self,k,np.frombuffer(v.tobytes(),dtype='<f8').reshape(v.shape))
    @property
    def latent_image_bytes(self):return self.source.vertices.shape[0]*self.source.vertices.shape[1]*len(self.translation)*8+self.translation.nbytes
    @property
    def affine_bytes(self):return self.matrix.nbytes+self.translation.nbytes


def joint_image(images):
    if type(images)is not tuple or len(images)<2 or any(type(x)is not AffineImage for x in images):raise ValueError('explicit affine images')
    first=images[0].source
    # Same actual source cell object; equal numeric code in a different
    # observation is not permission to correlate distinct factual sources.
    if any(v.source is not first for v in images):raise ValueError('common exact source cell object required')
    return AffineImage(first,np.column_stack(tuple(v.matrix for v in images)),np.concatenate(tuple(v.translation for v in images)))

@dataclass(frozen=True)
class SupportBounds:
    lower:tuple[float,...]
    upper:tuple[float,...]
    outward_pad:tuple[float,...]
    execution_permitted:bool=field(default=False,init=False)


def support_bounds(image,directions):
    if type(image)is not AffineImage:raise ValueError('explicit transport')
    U=np.asarray(directions,float)
    if U.ndim!=2 or U.shape[1]!=len(image.translation)or not 1<=len(U)<=512 or not np.isfinite(U).all()or (np.abs(U)>1e12).any():raise ValueError('bounded output support directions')
    F=len(image.source.depths);B=(image.matrix@U.T).T.reshape(len(U),F,2);V=image.source.vertices
    Z=np.einsum('rfc,fvc->rfv',B,V);offset=U@image.translation
    lo=offset+Z.min(-1).sum(-1);hi=offset+Z.max(-1).sum(-1)
    # Conservative forward-error budget for finite bounded float64 dot,
    # min/max and reduction operations, including barycentric plane
    # embedding and exact affine image of represented vertices. Exact
    # rational oracle independently available for selected supports.
    coeff=(np.abs(image.matrix)@np.abs(U).T).T.reshape(len(U),F,2)
    magnitude=np.einsum('rfc,fvc->rfv',coeff,np.abs(V)).max(-1).sum(-1)+np.abs(U)@np.abs(image.translation)
    n=64*(image.matrix.shape[0]+image.matrix.shape[1]+F+16);eps=np.finfo(float).eps;gamma=n*eps/(1-n*eps)
    pad=gamma*np.maximum(1.,magnitude);lower=np.nextafter(lo-pad,-np.inf);upper=np.nextafter(hi+pad,np.inf)
    return SupportBounds(tuple(map(float,lower)),tuple(map(float,upper)),tuple(map(float,pad)))


def exact_support_oracle(image,direction):
    """Exact rational support for represented float64 constants, slow audit."""
    u=tuple(Fraction.from_float(float(v))for v in direction)
    if len(u)!=len(image.translation):raise ValueError('support width')
    t=sum(Fraction.from_float(float(x))*y for x,y in zip(image.translation,u,strict=True));coeff=[sum(Fraction.from_float(float(M))*v for M,v in zip(row,u,strict=True))for row in image.matrix]
    lo=hi=t
    for f,vertices in enumerate(image.source.vertices):
        values=[sum(Fraction.from_float(float(x))*coeff[2*f+j]for j,x in enumerate(v))for v in vertices];lo+=min(values);hi+=max(values)
    return lo,hi


def encode_source(raw,mean,scale):
    """FIT-only affine standardized pairs→bounded simplex via stable softmax.

    Applied identically to exact full-coordinate and all cell code controls.
    No clipping or target information; the learned affine alignment is on
    this local tangent geometry, not an affine model of original raw data.
    """
    x=np.asarray(raw,float);mean=np.asarray(mean,float);scale=np.asarray(scale,float)
    if x.shape[-1]!=len(mean)or len(mean)%2 or scale.shape!=mean.shape or not np.isfinite(x).all()or not np.isfinite(mean).all()or not np.isfinite(scale).all()or np.any(scale<=0):raise ValueError('finite source normalization')
    z=((x-mean)/scale).reshape(*x.shape[:-1],-1,2)
    if not np.isfinite(z).all():raise ValueError("finite standardized source")
    a=np.concatenate((z,np.zeros((*z.shape[:-1],1))),axis=-1);a-=a.max(-1,keepdims=True);p=np.exp(a);p/=p.sum(-1,keepdims=True)
    tangent=(p@_SIMPLEX).reshape(*x.shape[:-1],len(mean));return p,tangent
