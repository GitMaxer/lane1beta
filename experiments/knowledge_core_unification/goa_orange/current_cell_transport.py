"""Strict current HKB source cell through a current source-qualified chart map.

Uses G74's exact cold/current receipt verification and CSA29's existing
support-only exact refit (no new source authority). G77-style separate
cell/model/decision bindings. Common source receipt, one joint support,
never a learned target truth certificate. Caller serializes owner writes.
"""
from __future__ import annotations
from dataclasses import dataclass,field,replace
from fractions import Fraction
from hashlib import sha256
from time import perf_counter
from itertools import combinations,product
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query,encode
from .cross_space import _SIMPLEX
from .cycle_sync_hkb import SyncProof,qualify_sync_current
from .exact_scope import exact_region_sha
from .triangle_transport import triangle_cell,AffineImage,joint_image,support_bounds,exact_support_oracle
from ..goa_orange_integration.observed_facet_bounds import FacetRequest
from ..goa_orange_integration.triangular_facet_wire import verify_current_triangle_wire,decode_triangle_wire
from ..goa_orange_integration.quantized_facet_wire import verify_current_precision_wire,decode_precision

@dataclass(frozen=True)
class CurrentCellTransport:
    status:str
    codec:str|None=None
    cell_binding_sha:str|None=None
    model_sha:str|None=None
    decision_sha:str|None=None
    lower:tuple=()
    upper:tuple=()
    independent_lower:tuple=()
    independent_upper:tuple=()
    logical_bits:int=0
    coordinate_wire_bytes:int=0
    receipt_wire_bytes:int=0
    source_calls:int|None=0
    source_bytes:int|None=0
    support_calls:int=0
    support_bytes:int=0
    support_inspected:int=0
    model_bytes:int=0
    geometry_bytes:int=0
    materialized_image_bytes:int=0
    verify_ms:float=0.
    refit_ms:float=0.
    support_ms:float=0.
    roles:tuple=()
    pins:tuple=()
    execution_permitted:bool=field(default=False,init=False)


def current_cell_spec(proof,source,request):
    """Exact chart scope for G74. Query role must match the fitted chart."""
    if type(proof)is not SyncProof or type(request)is not FacetRequest or type(source)is not int or not 0<=source<3 or len(proof.support)!=3:
        raise ValueError('explicit source-qualified chart and request')
    if request.anchor in {v.anchor for v in (*proof.pairs,*proof.cal)}:raise ValueError('disjoint query source')
    r=proof.support[source];q=Query.parse(request.packet)
    if len(q.orientations)!=1 or q.uncertain or (q.scope,q.context,q.time)!=(r.spec.scope,r.spec.context,r.spec.time):raise ValueError('wrong source role/time/context')
    o=q.orientations[0];role=(q.scope,q.context,q.time,o.predicate,o.from_role,o.to_role)
    known={(v.roles[0],v.roles[1],v.roles[2],v.roles[3],v.roles[4],v.roles[6])for v in r.receipts}
    if known!={role}:raise ValueError('query source role differs from fitted support')
    return replace(r.spec,packets=(request.packet,))


def affine_from_shared(model,source,target):
    # Fold existing qualified local gauge into raw simplex tangent affine
    # coefficients; inverse computed only for already measured full rank.
    W=model.matrices;S=model.scales;mu=model.means;t=model.offsets
    A=np.linalg.solve(W[target].T,(W[source]/S[source][:,None]).T).T*S[target][None,:]
    offset=t[source]-t[target]-(mu[source]/S[source])@W[source]
    b=np.linalg.solve(W[target].T,offset)*S[target]+mu[target]
    return A,b


def _polygon_vertices(lo,hi):
    # Exact rational vertices of a 3D interval intersected with sum=1.
    # G74 intervals already conservatively widened for near-simplex input.
    l=tuple(Fraction.from_float(float(v))for v in lo);h=tuple(Fraction.from_float(float(v))for v in hi);verts=set()
    for i,j in combinations(range(3),2):
        k=3-i-j
        for a,b in product((l[i],h[i]),(l[j],h[j])):
            v=[Fraction(0)]*3;v[i]=a;v[j]=b;v[k]=1-a-b
            if all(l[q]<=v[q]<=h[q]for q in range(3)):verts.add(tuple(v))
    if not verts:raise ValueError('empty interval-simplex cell')
    return tuple(sorted(verts))


def polygon_support(envelope,A,b,U,*,oracle=False):
    """Strong exact simplex-intersected box support, not outer Cartesian box."""
    verts=tuple(_polygon_vertices(l,h)for l,h in zip(envelope.lo,envelope.hi,strict=True));V=tuple(np.asarray(v,float)@_SIMPLEX for v in verts);F=len(V);coeff=(A@U.T).T.reshape(len(U),F,2);abscoeff=(np.abs(A)@np.abs(U).T).T.reshape(len(U),F,2);offset=U@b
    lo=offset.copy();hi=offset.copy();mag=np.abs(U)@np.abs(b)
    for i,v in enumerate(V):
        z=coeff[:,i]@v.T;lo+=z.min(1);hi+=z.max(1);mag+=(abscoeff[:,i]@np.abs(v).T).max(1)
    n=64*(A.shape[0]+A.shape[1]+F+16);eps=np.finfo(float).eps;pad=(n*eps/(1-n*eps))*np.maximum(1.,mag)
    lower=np.nextafter(lo-pad,-np.inf);upper=np.nextafter(hi+pad,np.inf)
    if oracle:
        # Rational support on exact barycentric vertex coordinates and
        # represented S/A/U constants, independently verify float bounds.
        for r,u in enumerate(U):
            c=[sum(Fraction.from_float(float(x))*Fraction.from_float(float(y))for x,y in zip(row,u,strict=True))for row in A]
            z=sum(Fraction.from_float(float(x))*Fraction.from_float(float(y))for x,y in zip(b,u,strict=True));l=h=z
            for i,vv in enumerate(verts):
                cc=[sum(Fraction.from_float(float(_SIMPLEX[k,j]))*c[2*i+j]for j in range(2))for k in range(3)]
                values=[sum(x*y for x,y in zip(v,cc,strict=True))for v in vv];l+=min(values);h+=max(values)
            if Fraction.from_float(float(lower[r]))>l or Fraction.from_float(float(upper[r]))<h:raise ArithmeticError('box rational support not outward')
    return lower,upper,tuple(V)


def _near_simplex_pad(A,b,U,model,targets):
    # G74/G73 accepts simplex sums within 1e-10. Envelope covers the exact
    # normalized/projected simplex point; raw observed tangent difference
    # is bounded separately in the barycentric coefficient norm. Include
    # conservative numerical fold/solve margin for qualified inverses.
    coeff=(A@U.T).T.reshape(len(U),-1,2)@_SIMPLEX.T
    p=1.03e-10*np.sum(np.abs(coeff),axis=(1,2));cond=max(float(np.linalg.cond(model.matrices[i]))for i in targets)
    mag=np.abs(U)@np.abs(b)+np.sum(np.abs(A)@np.abs(U).T,axis=0)
    p+=256*np.finfo(float).eps*max(1.,cond)*(A.shape[0]+A.shape[1]+8)*np.maximum(1.,mag)
    return p


def _model_sha(proof,model):
    def arr(a):return tuple(a.shape),sha256(np.asarray(a,dtype='<f8').tobytes()).hexdigest()
    return sha256(encode(dict(version='goa.current-cell-affine-model.v1',namespace=proof.namespace,regions=tuple(exact_region_sha(r)for r in proof.support),
        pairs=tuple((p.edge,p.anchor,sha256(Query.parse(p.left).wire()).hexdigest(),sha256(Query.parse(p.right).wire()).hexdigest(),p.caller_group)for p in proof.pairs),
        cal=tuple((p.anchor,tuple(sha256(Query.parse(q).wire()).hexdigest()for q in p.packets),p.caller_group)for p in proof.cal),routes=proof.routes,tolerance=proof.tolerance,
        model=dict(kind=model.kind,fraction=model.fraction,matrices=tuple(arr(x)for x in model.matrices),offsets=tuple(arr(x)for x in model.offsets),means=tuple(arr(x)for x in model.means),scales=tuple(arr(x)for x in model.scales))))).hexdigest()


def transport_current_cell(body,proof,source,targets,request,wire,codec,directions,*,oracle=False):
    if (type(body)is not KnowledgeBody or type(proof)is not SyncProof or body._owner.namespace!=proof.namespace or type(targets)is not tuple or not targets
        or len(set(targets))!=len(targets)or any((source,t)not in proof.routes for t in targets)or codec not in ('triangle','box') or type(oracle)is not bool):
        return CurrentCellTransport('invalid_or_unqualified_route')
    try:spec=current_cell_spec(proof,source,request)
    except (ValueError,TypeError,AttributeError):return CurrentCellTransport('query_role_or_scope_mismatch')
    U=np.asarray(directions,float);d=2*len(spec.labels)
    if U.ndim!=2 or U.shape[1]!=d*len(targets)or not 1<=len(U)<=512 or not np.isfinite(U).all()or (np.abs(U)>1e12).any():return CurrentCellTransport('invalid_output_directions')
    # G74 verifier is the sole current cell authority. The wrapper does not
    # trust metadata/provenance from caller or treat G77 membership as map.
    t0=perf_counter()
    try:
        verified=(verify_current_triangle_wire(body,namespace=proof.namespace,spec=spec,request=request,wire=wire)if codec=='triangle'else
            verify_current_precision_wire(body,namespace=proof.namespace,spec=spec,request=request,wire=wire))
    except (ValueError,TypeError):return CurrentCellTransport('invalid_cell_wire',codec=codec,source_calls=None,source_bytes=None,verify_ms=1000*(perf_counter()-t0))
    verify_ms=1000*(perf_counter()-t0)
    if verified is None:return CurrentCellTransport('stale_or_unqualified_cell',codec=codec,source_calls=1,source_bytes=None,verify_ms=verify_ms)
    cell_,receipt=verified
    # Refuse a free-depth missing facet: G74 permits an absent facet with
    # zero requested bits for other algorithms, but affine transport here
    # must represent actual wholly observed source geometry, not completion.
    # Require positive precision for all facets; G74 verifier then ensures
    # each is actually observed. No missing-source fill.
    depths=cell_.depths if codec=='triangle'else decode_precision(receipt.precision)[1]
    if len(depths)!=len(spec.labels)or any(k<=0 for k in depths):return CurrentCellTransport('explicit_observed_source_required',codec=codec,source_calls=receipt.source_calls,source_bytes=receipt.source_bytes,verify_ms=verify_ms)
    current=qualify_sync_current(body,proof)
    common=dict(codec=codec,cell_binding_sha=receipt.binding_sha,logical_bits=receipt.logical_bits,coordinate_wire_bytes=receipt.coordinate_wire_bytes,receipt_wire_bytes=len(wire),
        source_calls=receipt.source_calls,source_bytes=receipt.source_bytes,support_calls=current.hkb_calls,support_bytes=current.receipt_bytes,support_inspected=current.hkb_inspected,verify_ms=verify_ms,refit_ms=current.refit_ms)
    if current.status!='current_support':return CurrentCellTransport(current.status,**common)
    model=current.model;start=perf_counter();maps=tuple(affine_from_shared(model,source,j)for j in targets);A=np.column_stack(tuple(x[0]for x in maps));b=np.concatenate(tuple(x[1]for x in maps));ilo=np.zeros(len(U));ihi=np.zeros(len(U));offset=0
    try:
        if codec=='triangle':
            cell=triangle_cell(cell_,receipt.binding_sha);images=tuple(AffineImage(cell,*m)for m in maps);joint=images[0]if len(images)==1 else joint_image(images);s=support_bounds(joint,U);lo,hi=np.asarray(s.lower),np.asarray(s.upper);geometry=cell.coordinate_bytes;materialized=joint.latent_image_bytes
            if oracle:
                for r in range(len(U)):
                    l,h=exact_support_oracle(joint,U[r]);assert Fraction.from_float(float(lo[r]))<=l and Fraction.from_float(float(hi[r]))>=h
            for img,j in zip(images,targets,strict=True):
                v=U[:,offset:offset+d];z=support_bounds(img,v);pad=_near_simplex_pad(img.matrix,img.translation,v,model,(j,));ilo+=np.asarray(z.lower)-pad;ihi+=np.asarray(z.upper)+pad;offset+=d
        else:
            lo,hi,V=polygon_support(cell_,A,b,U,oracle=oracle);geometry=sum(v.nbytes for v in V);materialized=sum(len(v)*len(b)*8 for v in V)+b.nbytes
            for (M,t),j in zip(maps,targets,strict=True):
                v=U[:,offset:offset+d];l,h,_=polygon_support(cell_,M,t,v);pad=_near_simplex_pad(M,t,v,model,(j,));ilo+=l-pad;ihi+=h+pad;offset+=d
        pad=_near_simplex_pad(A,b,U,model,targets);lo=np.nextafter(lo-pad,-np.inf);hi=np.nextafter(hi+pad,np.inf);ilo=np.nextafter(ilo,-np.inf);ihi=np.nextafter(ihi,np.inf)
    except (ValueError,ArithmeticError):return CurrentCellTransport('invalid_geometric_cell',**common)
    modelsha=_model_sha(proof,model);decision=sha256(encode(dict(version='goa.current-cell-affine-decision.v1',cell=receipt.binding_sha,model=modelsha,source=source,targets=targets,codec=codec,
        directions=U.tolist(),lower=tuple(map(float,lo)),upper=tuple(map(float,hi)),independent_lower=tuple(map(float,ilo)),independent_upper=tuple(map(float,ihi))))).hexdigest()
    roles=tuple(sorted({receipt.source.role,*(v.roles for r in proof.support for v in r.receipts)}));pins=tuple(sorted(set(receipt.source.pins)|{pin for r in proof.support for v in r.points for pin in v.pins}))
    return CurrentCellTransport('numeric_candidate_bounds_only',**common,model_sha=modelsha,decision_sha=decision,lower=tuple(map(float,lo)),upper=tuple(map(float,hi)),independent_lower=tuple(map(float,ilo)),independent_upper=tuple(map(float,ihi)),
        model_bytes=model.map_bytes,geometry_bytes=geometry,materialized_image_bytes=materialized,support_ms=1000*(perf_counter()-start),roles=roles,pins=pins)

@dataclass(frozen=True)
class CurrentFullTransport:
    status:str
    model_sha:str|None=None
    source_frame_sha:str|None=None
    numerical_target_candidate:tuple=()
    source_calls:int=0
    source_bytes:int=0
    support_calls:int=0
    support_bytes:int=0
    coordinate_bytes:int=0
    refit_ms:float=0.
    source_ms:float=0.
    map_ms:float=0.
    execution_permitted:bool=field(default=False,init=False)


def transport_current_full(body,proof,source,targets,request):
    """Strong full-coordinate current common-source baseline, one support
    refit and one exact observed source read for all explicit target routes.
    """
    from .cross_space import extract
    if type(body)is not KnowledgeBody or type(proof)is not SyncProof or body._owner.namespace!=proof.namespace or type(targets)is not tuple or not targets or len(set(targets))!=len(targets)or any((source,j)not in proof.routes for j in targets):return CurrentFullTransport('invalid_or_unqualified_route')
    try:spec=current_cell_spec(proof,source,request)
    except (ValueError,TypeError,AttributeError):return CurrentFullTransport('query_role_or_scope_mismatch')
    start=perf_counter();src=extract(body,(spec,));ms=1000*(perf_counter()-start)
    try:p=src.region(spec.key).point(request.anchor)
    except KeyError:return CurrentFullTransport('source_not_observed',source_calls=src.hkb_calls,source_bytes=src.receipt_bytes,source_ms=ms)
    if p.identity!=request.identity or Query.parse(request.packet).wire()not in {v.packet for v in p.evidence}:return CurrentFullTransport('source_identity_mismatch',source_calls=src.hkb_calls,source_bytes=src.receipt_bytes,source_ms=ms)
    current=qualify_sync_current(body,proof);common=dict(source_calls=src.hkb_calls,source_bytes=src.receipt_bytes,support_calls=current.hkb_calls,support_bytes=current.receipt_bytes,refit_ms=current.refit_ms,source_ms=ms)
    if current.status!='current_support':return CurrentFullTransport(current.status,**common)
    t0=perf_counter();x=np.asarray(p.coordinate);model=current.model;out=np.concatenate(tuple(model.predict(source,j,x)for j in targets));modelsha=_model_sha(proof,model)
    return CurrentFullTransport('numeric_candidate_only',modelsha,sha256(p.evidence[0].frame.wire()).hexdigest(),tuple(map(float,out)),coordinate_bytes=x.nbytes,map_ms=1000*(perf_counter()-t0),**common)


def verify_current_transport_decision(body,proof,source,targets,request,wire,codec,directions,expected):
    """Requalify actual cell and actual map; then compare old decision.

    No digest-alone authority and no extra source reads beyond one current
    transport. Timings/read-counter fields are observations, not the proof.
    """
    if type(expected)is not CurrentCellTransport or expected.status!='numeric_candidate_bounds_only':return None
    now=transport_current_cell(body,proof,source,targets,request,wire,codec,directions)
    if now.status!='numeric_candidate_bounds_only':return None
    fields=('codec','cell_binding_sha','model_sha','decision_sha','lower','upper','independent_lower','independent_upper','logical_bits','coordinate_wire_bytes','receipt_wire_bytes','roles','pins')
    return now if all(getattr(now,k)==getattr(expected,k)for k in fields)else None
