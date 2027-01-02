"""Read-only current chart cell → explicit continuous phase-domain geometry."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode
from ..goa_orange.cross_space import _SIMPLEX
from .current_facet_scope import _CurrentFacetScope
from .triangular_facet_geometry import TriangleEnvelope,triangular_envelope
from .triangular_facet_wire import encode_triangle_wire,decode_triangle_wire
from .phase_fractional_geometry import LiftedPhaseCell,fractional_lifted_arc,_ratio
from .phase_arc_geometry import exact_phase,resonance_bounds

@dataclass(frozen=True)
class PhaseBasis:
    matrix:np.ndarray=field(compare=False)
    bias:np.ndarray=field(compare=False)
    digest:str=field(init=False)
    def __post_init__(self):
        a,b=np.asarray(self.matrix),np.asarray(self.bias)
        if a.ndim!=2 or not 1<=a.shape[0]<=256 or not 2<=a.shape[1]<=128 or a.shape[1]%2 or b.shape!=(a.shape[0],):raise ValueError('bounded phase basis shape')
        a=np.array(a,dtype='<f8',copy=True);b=np.array(b,dtype='<f8',copy=True)
        if not np.isfinite(a).all()or not np.isfinite(b).all()or(np.abs(a)>1e3).any()or(np.abs(b)>1e3).any():raise ValueError('bounded phase basis coefficients')
        ident=sha256(encode(dict(version='goa.explicit-phase-basis.v1',shape=a.shape,matrix=a.tobytes().hex(),bias=b.tobytes().hex()))).hexdigest()
        object.__setattr__(self,'matrix',np.frombuffer(a.tobytes(),dtype='<f8').reshape(a.shape));object.__setattr__(self,'bias',np.frombuffer(b.tobytes(),dtype='<f8'));object.__setattr__(self,'digest',ident)

def _image(cell,a,b,extra_scale=None):
    if type(cell)is not TriangleEnvelope or a.shape[1]!=2*len(cell.depths):raise ValueError('compatible explicit phase cell')
    chart=cell.vertices@_SIMPLEX
    values=np.einsum('mfd,fvd->mfv',a.reshape(len(a),-1,2),chart)
    low=values.min(-1).sum(-1)+b;high=values.max(-1).sum(-1)+b
    scale=np.maximum(1.,np.abs(a).sum(-1)+np.abs(b))
    if extra_scale is not None:scale=np.maximum(scale,extra_scale)
    # Cover admitted near-simplex perturbation, exact dyadic cell rounding,
    # full operand cancellation in independently evaluated phase bases.
    pad=(4e-10+2048*np.finfo(float).eps)*scale
    return LiftedPhaseCell(low-pad,high+pad,cell.logical_bits)

def phase_image(cell,basis):
    if type(basis)is not PhaseBasis:raise ValueError('explicit bounded phase basis')
    return _image(cell,basis.matrix,basis.bias)

def shared_phase_difference(cell,a,b):
    if type(a)is not PhaseBasis or type(b)is not PhaseBasis or a.matrix.shape!=b.matrix.shape:raise ValueError('compatible explicit phase bases')
    # One single actual cell passed by construction. Do not compare
    # caller-supplied numerically equal but distinct cells as correlated.
    scale=np.abs(a.matrix).sum(-1)+np.abs(b.matrix).sum(-1)+np.abs(a.bias)+np.abs(b.bias)
    return _image(cell,a.matrix-b.matrix,a.bias-b.bias,scale)

def independent_phase_difference(a,b,*,shared_storage=False):
    if type(a)is not LiftedPhaseCell or type(b)is not LiftedPhaseCell or a.lo.shape!=b.lo.shape or type(shared_storage)is not bool:raise ValueError('compatible independent lifted images')
    return LiftedPhaseCell(a.lo-b.hi,a.hi-b.lo,max(a.logical_bits,b.logical_bits)if shared_storage else a.logical_bits+b.logical_bits)

@dataclass(frozen=True)
class CurrentPhasePair:
    namespace:str
    scope_sha:str
    query_sha:str
    anchor:str
    identity:str
    basis_a_sha:str
    basis_b_sha:str
    ratio:tuple
    cell_packet:bytes
    actual_depths:tuple
    requested_depths:tuple
    missing_policy:str
    source:object
    a_bounds:tuple
    b_bounds:tuple
    independent_lift:tuple
    shared_lift:tuple
    independent_score:tuple
    shared_score:tuple
    binding_sha:str
    logical_bits:int
    source_calls:int
    source_bytes:int
    execution_permitted:bool=field(default=False,init=False)

def _pair_preflight(body,namespace,spec,request,basis_a,basis_b,depths,ratio,missing,engine,_pool=None):
    if type(basis_a)is not PhaseBasis or type(basis_b)is not PhaseBasis or basis_a.matrix.shape!=basis_b.matrix.shape or basis_a.matrix.shape[1]!=2*len(spec.labels):raise ValueError('compatible explicit phase bases')
    if type(ratio)is not tuple or len(ratio)!=2 or missing not in ('free','refuse')or engine not in ('scalar','vectorized'):raise ValueError('bounded phase image policy')
    m,n=_ratio(*ratio);k=np.asarray(depths)
    if k.shape!=(len(spec.labels),)or k.dtype.kind not in 'iu' or (k<0).any()or(k>16).any():raise ValueError('bounded phase cell precision')
    k=k.astype(np.int64,copy=True);scope=_CurrentFacetScope(body,namespace,spec,(),(request,),1,_pool)
    return scope,k,m,n

def _pair_from_scope(scope,k,m,n,request,basis_a,basis_b,missing,engine):
    namespace=scope.namespace;spec=scope.spec;requested=tuple(map(int,k))
    if scope.status!='ready':return None
    p,why,proof=scope.current(request)
    if why is not None:return None
    valid=np.isfinite(p).all(-1)
    if missing=='refuse' and ((k>0)&~valid).any():return None
    k=np.where(valid,k,0);cell=triangular_envelope(p,k,engine=engine)
    wire=encode_triangle_wire(cell);cell=decode_triangle_wire(wire,engine=engine)
    a=phase_image(cell,basis_a);b=phase_image(cell,basis_b)
    independent=independent_phase_difference(a,b,shared_storage=True);shared=shared_phase_difference(cell,basis_a,basis_b)
    zero=exact_phase(np.zeros(len(a.lo)))
    ia=resonance_bounds(zero,fractional_lifted_arc(independent,m,n));sa=resonance_bounds(zero,fractional_lifted_arc(shared,m,n))
    def bounds(z):return tuple(map(float,z.lo)),tuple(map(float,z.hi))
    sh=sha256(encode(dict(namespace=namespace,chart=spec.key,scope=spec.scope,context=spec.context,time=spec.time,labels=spec.labels))).hexdigest();q=scope.ref_wire(request)[2]
    args=dict(version='goa.current-phase-pair.v1',scope=sh,query=q,anchor=request.anchor,identity=request.identity,frame=proof.frame_sha,
        basis_a=basis_a.digest,basis_b=basis_b.digest,ratio=(m,n),requested_depths=requested,missing=missing,wire=wire.hex(),a=bounds(a),b=bounds(b),independent=bounds(independent),shared=bounds(shared),
        independent_score=(ia.lower,ia.upper),shared_score=(sa.lower,sa.upper))
    bind=sha256(encode(args)).hexdigest()
    return CurrentPhasePair(namespace,sh,q,request.anchor,request.identity,basis_a.digest,basis_b.digest,(m,n),wire,tuple(map(int,k)),requested,missing,proof,bounds(a),bounds(b),
        bounds(independent),bounds(shared),(ia.lower,ia.upper),(sa.lower,sa.upper),bind,cell.logical_bits,scope.source_calls,scope.source_bytes)

def issue_current_phase_pair(body,*,namespace,spec,request,basis_a,basis_b,depths,ratio=(1,1),missing='free',engine='vectorized'):
    scope,k,m,n=_pair_preflight(body,namespace,spec,request,basis_a,basis_b,depths,ratio,missing,engine)
    return _pair_from_scope(scope,k,m,n,request,basis_a,basis_b,missing,engine)

def verify_current_phase_pair(body,*,namespace,spec,request,basis_a,basis_b,receipt):
    if type(receipt)is not CurrentPhasePair:return None
    e=decode_triangle_wire(receipt.cell_packet)
    now=issue_current_phase_pair(body,namespace=namespace,spec=spec,request=request,basis_a=basis_a,basis_b=basis_b,depths=receipt.requested_depths,ratio=receipt.ratio,missing=receipt.missing_policy)
    # Compare every output value as well as digest; detached caller-owned
    # hashes are never authority.
    return now if now==receipt else None
