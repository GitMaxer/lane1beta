"""Actual paired HKB current source basis alignment, circle-only advisory."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import Query,encode
from ..goa_orange.cross_space import RegionSpec,_SIMPLEX
from ..goa_orange.phase_alignment import fit_orientation,PhaseMap
from .current_facet_scope import _CurrentFacetScope,_CurrentFramePool
from .current_phase_image import PhaseBasis,phase_image
from .triangular_facet_geometry import triangular_envelope
from .triangular_facet_wire import encode_triangle_wire
from .phase_fractional_geometry import fractional_lifted_arc
from .phase_arc_geometry import TAU

@dataclass(frozen=True)
class FPEAnchorPair:
    left:object
    right:object
    group:int

@dataclass(frozen=True)
class FPEAlignmentProof:
    namespace:str
    specs:tuple
    basis_a:PhaseBasis
    basis_b:PhaseBasis
    fit:tuple
    cal:tuple
    permute:bool
    tolerance:float
    support:tuple
    model:PhaseMap
    model_sha:str
    max_cal_error:float
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class FPEAlignmentResult:
    status:str
    proof:FPEAlignmentProof|None
    source_calls:int
    source_bytes:int
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class FPEProjection:
    status:str
    model_sha:str|None
    source:object
    cell_packet:bytes|None
    aligned_basis_sha:str|None
    centers:tuple
    radii:tuple
    binding_sha:str|None
    source_calls:int
    source_bytes:int
    fractional_lift_qualified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def _groups(witness):
    parent=list(range(len(witness)));seen={}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,ss in enumerate(witness):
        for token in ss:
            if token in seen:
                x,y=root(i),root(seen[token]);parent[max(x,y)]=min(x,y)
            else:seen[token]=i
    return np.array([root(i)for i in range(len(witness))])

def _prepare(body,namespace,specs,a,b,fit,cal,permute,tolerance,max_reads):
    if type(specs)is not tuple or len(specs)!=2 or any(type(s)is not RegionSpec for s in specs)or specs[0].key==specs[1].key or (specs[0].scope,specs[0].time)!=(specs[1].scope,specs[1].time):raise ValueError('explicit paired chart specs')
    if type(a)is not PhaseBasis or type(b)is not PhaseBasis or a.matrix.shape[1]!=2*len(specs[0].labels)or b.matrix.shape[1]!=2*len(specs[1].labels)or len(a.bias)!=len(b.bias):raise ValueError('compatible explicit phase basis layouts')
    if type(fit)is not tuple or type(cal)is not tuple or len(fit)<4 or len(cal)<2 or len(fit)+len(cal)>64 or type(permute)is not bool or not np.isfinite(tolerance)or not 0<tolerance<=2:raise ValueError('bounded fit/cal policy')
    rows=(*fit,*cal)
    if any(type(p)is not FPEAnchorPair or type(p.group)is not int or not 0<=p.group<2**31 for p in rows):raise ValueError('typed explicit anchor pairs')
    left=tuple(p.left for p in rows);right=tuple(p.right for p in rows)
    # Scope validates raw query/role/identity for each chart before reads.
    scopes=(_CurrentFacetScope(body,namespace,specs[0],(),left,max_reads),_CurrentFacetScope(body,namespace,specs[1],(),right,max_reads))
    if any((p.left.anchor,p.left.identity)!=(p.right.anchor,p.right.identity)for p in rows)or len({p.left.anchor for p in rows})!=len(rows):raise ValueError('distinct paired observed endpoint inventory')
    if sum(sum(len(r.packet)for r in s.packets)+sum(len(p)for p in s.spec.packets)for s in scopes)>16<<20:raise ValueError('aggregate phase support raw cap')
    return rows,scopes

def fit_current_fpe_alignment(body,*,namespace,specs,basis_a,basis_b,fit,cal,permute=False,tolerance=.05,max_reads=4096):
    rows,scopes=_prepare(body,namespace,specs,basis_a,basis_b,fit,cal,permute,tolerance,max_reads)
    if any(s.status!='ready'for s in scopes):return FPEAlignmentResult(next(s.status for s in scopes if s.status!='ready'),None,0,0)
    packets=set(pk for s in scopes for pk in s.packets.values())
    if len(packets)>max_reads:return FPEAlignmentResult('insufficient_read_budget',None,0,0)
    pool=_CurrentFramePool(body,namespace,packets)
    scopes=(_CurrentFacetScope(body,namespace,specs[0],(),tuple(p.left for p in rows),max_reads,pool),
            _CurrentFacetScope(body,namespace,specs[1],(),tuple(p.right for p in rows),max_reads,pool))
    def out(status,proof=None):return FPEAlignmentResult(status,proof,pool.source_calls,pool.source_bytes)
    try:
        witness=[];xs=[];ys=[];support=[]
        for pair in rows:
            x,why,p=scopes[0].current(pair.left);y,why2,q=scopes[1].current(pair.right)
            if why is not None or why2 is not None or not np.isfinite(x).all()or not np.isfinite(y).all():return out('unqualified_support')
            turns=(basis_a.matrix@(x@_SIMPLEX).ravel()+basis_a.bias,basis_b.matrix@(y@_SIMPLEX).ravel()+basis_b.bias)
            xs.append(np.exp(1j*TAU*np.remainder(turns[0],1.)));ys.append(np.exp(1j*TAU*np.remainder(turns[1],1.)))
            witness.append({('caller',pair.group),*(('actual',pin[2])for pin in (*p.pins,*q.pins))})
            support.append((scopes[0].ref_wire(pair.left),scopes[1].ref_wire(pair.right),p,q))
        g=_groups(witness);n=len(fit);F=set(g[:n]);C=set(g[n:])
        if len(F)<4 or len(C)<2 or F&C:return out('independent_support_refused')
        x=np.stack(xs);y=np.stack(ys)
        try:model=fit_orientation(x[:n],y[:n],g[:n],permute=permute)
        except ValueError:return out('fit_refused')
        error=float(np.max(abs(model.apply(x[n:])-y[n:])))
        if error>tolerance:return out('independent_cal_refused')
        ident=sha256(encode(dict(version='goa.fpe-alignment.v1',namespace=namespace,charts=tuple((s.key,s.scope,s.context,s.time,s.labels)for s in specs),
            bases=(basis_a.digest,basis_b.digest),support=tuple((l,r,p.frame_sha,q.frame_sha,p.pins,q.pins,p.role,q.role)for l,r,p,q in support),
            groups=tuple(map(int,g)),permutation=model.permutation,rotor=tuple((float(z.real),float(z.imag))for z in model.rotor),permute=permute,tolerance=float(tolerance),cal_error=error))).hexdigest()
        proof=FPEAlignmentProof(namespace,specs,basis_a,basis_b,fit,cal,permute,float(tolerance),tuple(support),model,ident,error)
        pool.guard();return out('candidate_alignment',proof)
    finally:pool.close()

def project_current_fpe_alignment(body,*,proof,request,depths,missing='free',max_reads=4096):
    if type(proof)is not FPEAlignmentProof or missing not in ('free','refuse'):raise ValueError('typed phase orientation proof')
    k=np.asarray(depths);spec=proof.specs[0]
    if k.shape!=(len(spec.labels),)or k.dtype.kind not in 'iu' or (k<0).any()or(k>16).any():raise ValueError('bounded source projection depth')
    k=k.astype(np.int64,copy=True)
    # Validate query role/scope and disjointness before reading support.
    scope=_CurrentFacetScope(body,proof.namespace,spec,(),(request,),max_reads)
    if request.anchor in {p.left.anchor for p in (*proof.fit,*proof.cal)} or request.identity in {p.left.identity for p in (*proof.fit,*proof.cal)}:raise ValueError('query support identity overlap')
    o=Query.parse(request.packet).orientations[0];prior=Query.parse(proof.fit[0].left.packet).orientations[0]
    if (o.predicate,o.from_role,o.to_role)!=(prior.predicate,prior.from_role,prior.to_role):raise ValueError('query role orientation changed')
    # One owner/journal epoch across support requalification AND projection.
    # No support read if the explicit aggregate query budget cannot fit.
    rows,support_scopes=_prepare(body,proof.namespace,proof.specs,proof.basis_a,proof.basis_b,
                                 proof.fit,proof.cal,proof.permute,proof.tolerance,max_reads)
    declared={pk for s in support_scopes for pk in s.packets.values()}|set(scope.packets.values())
    if len(declared)>max_reads:
        return FPEProjection('insufficient_query_budget',None,None,None,None,(),(),None,0,0)
    epoch=_CurrentFramePool(body,proof.namespace,declared)
    actual=fit_current_fpe_alignment(body,namespace=proof.namespace,specs=proof.specs,basis_a=proof.basis_a,basis_b=proof.basis_b,
        fit=proof.fit,cal=proof.cal,permute=proof.permute,tolerance=proof.tolerance,max_reads=max_reads)
    epoch.guard()
    calls=actual.source_calls;bb=actual.source_bytes
    def denied(status):return FPEProjection(status,None,None,None,None,(),(),None,calls,bb)
    if actual.proof!=proof:return denied('stale_or_unqualified_alignment')
    if calls+1>max_reads:return denied('insufficient_query_budget')
    if scope.status!='ready':return denied(scope.status)
    p,why,source=scope.current(request);calls+=scope.source_calls;bb+=scope.source_bytes
    epoch.guard()
    result=_project_from_current(proof,scope,request,k,missing,p,why,source,calls,bb)
    epoch.guard()
    return result

def _project_from_current(proof,scope,request,k,missing,p,why,source,calls,bb):
    def denied(status):return FPEProjection(status,None,None,None,None,(),(),None,calls,bb)
    if why is not None:return denied('unqualified_query')
    known=np.isfinite(p).all(-1)
    if missing=='refuse' and ((k>0)&~known).any():return denied('missing_projected_facet')
    cell=triangular_envelope(p,np.where(known,k,0),engine='vectorized');wire=encode_triangle_wire(cell)
    perm=np.asarray(proof.model.permutation);rotor=np.angle(np.asarray(proof.model.rotor))/TAU
    # Circle alignment supplies no fractional winding. Use modulo bias,
    # and expose only circular intervals; no arbitrary fractional lift.
    aligned=PhaseBasis(proof.basis_a.matrix[perm],np.remainder(proof.basis_a.bias[perm]+rotor,1.))
    arc=fractional_lifted_arc(phase_image(cell,aligned),1,1)
    center=tuple(map(float,arc.center));radius=tuple(map(float,arc.radius))
    bind=sha256(encode(dict(version='goa.fpe-alignment-projection.v1',model=proof.model_sha,query=scope.ref_wire(request),frame=source.frame_sha,
        requested=tuple(map(int,k)),missing=missing,actual=cell.depths,wire=wire.hex(),aligned_basis=aligned.digest,center=center,radius=radius))).hexdigest()
    return FPEProjection('numeric_phase_candidate_only',proof.model_sha,source,wire,aligned.digest,center,radius,bind,calls,bb)
