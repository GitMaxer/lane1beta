"""Experimental multi-chart current phase expression, no native/source authority.

A declared common output coordinate convention is a caller choice,
not evidence of semantic alignment. Physical source reads may share
an exact canonical query, but algebraic atom identity additionally
requires the exact chart scope and representation. All caches and
correlations are call-local under a caller-serialized current owner.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode
from ..goa_orange.cross_space import RegionSpec,Receipt
from .observed_facet_bounds import FacetRequest,_bounded_name
from .current_facet_scope import _CurrentFacetScope,_CurrentFramePool
from .current_phase_expression import _terms
from .current_phase_image import PhaseBasis,phase_image
from .quantized_facet_wire import _scope_sha
from .role_refinement import _field
from .triangular_facet_geometry import triangular_envelope
from .triangular_facet_wire import encode_triangle_wire,decode_triangle_wire
from .phase_fractional_geometry import fractional_lifted_arc,_ratio
from .phase_lineage import PhaseBindingScope
from .phase_arc_geometry import resonance_bounds


def _sha(obj):
    return sha256(encode(obj)).hexdigest()


@dataclass(frozen=True)
class ScopedPhaseAtom:
    name:str
    spec:RegionSpec
    request:FacetRequest
    basis:PhaseBasis
    convention:str
    depths:tuple
    ratio:tuple=(1,1)


@dataclass(frozen=True)
class ScopedPhaseRead:
    query_sha:str
    status:str
    frame_sha:str
    pins:tuple
    role:tuple
    execution_permitted:bool=field(default=False,init=False)


@dataclass(frozen=True)
class ScopedPhaseEvidence:
    names:tuple
    scope_sha:str
    chart:tuple
    query_sha:str
    anchor:str
    identity:str
    basis_sha:str
    requested_depths:tuple
    actual_depths:tuple
    ratio:tuple
    cell_packet:bytes
    source:object
    lift:tuple
    center:tuple
    radius:tuple
    logical_bits:int
    execution_permitted:bool=field(default=False,init=False)


@dataclass(frozen=True)
class MultiScopePhaseExpression:
    namespace:str
    convention:str
    planes:int
    basis_sha:str
    recipe_sha:str
    source_sha:str|None
    model_sha:str|None
    status:str
    reads:tuple
    atoms:tuple
    independent_score:tuple|None
    shared_score:tuple|None
    decision_sha:str|None
    source_calls:int
    source_bytes:int
    unique_coordinate_bits:int
    coordinate_wire_bytes:int
    execution_permitted:bool=field(default=False,init=False)


def _chart(spec):
    return (spec.key,spec.scope,spec.context,spec.time,spec.labels)


def _raw_scoped_atom_bytes(atoms):
    if type(atoms)is not tuple or not 1<=len(atoms)<=32 or any(type(a)is not ScopedPhaseAtom for a in atoms):
        raise ValueError('bounded typed scoped phase atoms')
    for a in atoms:
        if type(a.spec)is not RegionSpec or type(a.request)is not FacetRequest or type(a.request.packet)is not bytes:
            raise ValueError('typed explicit chart and request')
    return sum(len(a.request.packet)+sum(len(p)for p in a.spec.packets)for a in atoms)


def _preflight(body,namespace,convention,planes,atoms,query_terms,candidate_terms,missing,max_reads):
    if type(body)is not KnowledgeBody:raise ValueError('explicit current HKB owner')
    _bounded_name(namespace);_bounded_name(convention)
    if type(planes)is not int or not 1<=planes<=256 or missing not in ('free','refuse')or type(max_reads)is not int or not 1<=max_reads<=128:
        raise ValueError('bounded explicit phase expression policy')
    if type(atoms)is not tuple or not 1<=len(atoms)<=32 or any(type(a)is not ScopedPhaseAtom for a in atoms):
        raise ValueError('bounded typed scoped phase atoms')
    for a in atoms:
        _bounded_name(a.name)
        if type(a.spec)is not RegionSpec or type(a.request)is not FacetRequest or type(a.request.packet)is not bytes:
            raise ValueError('typed explicit chart and request')
        if type(a.convention)is not str or a.convention!=convention:
            raise ValueError('conflicting caller-declared common phase convention')
        if type(a.basis)is not PhaseBasis or a.basis.matrix.shape!=(planes,2*len(a.spec.labels)):
            raise ValueError('basis must map local chart to declared common plane layout')
    names={a.name for a in atoms}
    if len(names)!=len(atoms):raise ValueError('unique phase atom names')
    qt=_terms(query_terms,names);ct=_terms(candidate_terms,names)
    if {n for n,_ in (*qt,*ct)}!=names:raise ValueError('only explicitly used phase atoms')
    # Aggregate raw input budget before parsing any chart or candidate.
    # Repeated caller inventories are charged as supplied, not hidden by aliases.
    if _raw_scoped_atom_bytes(atoms)>16<<20:
        raise ValueError('aggregate explicit phase request byte cap')
    prepared=[];keys={};names_by={};name_key={};expect={};packets={}
    for a in atoms:
        k=np.asarray(a.depths)
        if k.shape!=(len(a.spec.labels),)or k.dtype.kind not in 'iu' or (k<0).any()or(k>16).any()or type(a.ratio)is not tuple or len(a.ratio)!=2:
            raise ValueError('bounded explicit scoped source geometry')
        k=tuple(map(int,k));ratio=_ratio(*a.ratio)
        # Reuse exact single-chart typed scope validation; no graph expansion.
        scope=_CurrentFacetScope(body,namespace,a.spec,(),(a.request,),1)
        packet=scope.packets[a.request];ref=scope.ref_wire(a.request)
        e=(a.request.anchor,a.request.identity)
        if packet in expect and expect[packet]!=e:
            raise ValueError('contradictory canonical source expectation')
        expect[packet]=e;packets.setdefault(packet,None)
        sh=_scope_sha(namespace,a.spec);chart=_chart(a.spec)
        key=(packet,chart,a.basis.digest,k,ratio)
        names_by.setdefault(key,[]).append(a.name);name_key[a.name]=key
        if key not in keys:keys[key]=(a,k,ratio,sh,ref[2],packet,chart)
        prepared.append((a.name,sh,chart,ref,a.basis.digest,k,ratio))
    if sum(2*sum(v[1])for v in keys.values())>8192:raise ValueError('aggregate unique representation precision cap')
    def term_map(terms):
        out={}
        for name,k in terms:
            key=name_key[name];out[key]=out.get(key,0)+k
        return out
    qm,cm=term_map(qt),term_map(ct)
    if any(abs(qm.get(pk,0)-cm.get(pk,0))>16 for pk in set(qm)|set(cm)):
        raise ValueError('bounded canonical phase difference multiplicity')
    basis_sha=_sha(dict(version='goa.scoped-phase-bases.v1',convention=convention,planes=planes,
                        manifest=tuple((a,sh,chart,digest)for a,sh,chart,_,digest,_,_ in prepared)))
    recipe=_sha(dict(version='goa.scoped-phase-expression.v1',namespace=namespace,bases=basis_sha,
                     atoms=tuple(prepared),query=qt,candidate=ct,missing=missing))
    status='foreign_namespace'if body._owner.namespace!=namespace else 'insufficient_read_budget'if len(packets)>max_reads else 'ready'
    return keys,names_by,name_key,qt,ct,basis_sha,recipe,status


def issue_multi_scope_phase_expression(body,*,namespace,convention,planes,atoms,query_terms,candidate_terms,missing='free',max_reads=128,_pool=None):
    keys,names_by,name_key,qt,ct,basis_sha,recipe,status=_preflight(body,namespace,convention,planes,atoms,query_terms,candidate_terms,missing,max_reads)
    if _pool is not None:
        if type(_pool)is not _CurrentFramePool:raise ValueError('private current frame pool required')
        _pool.qualify(body,namespace,(v[5]for v in keys.values()))
    cache={};reads=[];ev=[];bits=byte_count=source_bytes=0

    def finish(state,model=None,ind=None,shared=None,decision=None):
        source=_sha(dict(version='goa.scoped-phase-sources.v1',namespace=namespace,
                         reads=tuple((r.query_sha,r.status,r.frame_sha,r.pins,r.role)for r in reads)))if reads else None
        return MultiScopePhaseExpression(namespace,convention,planes,basis_sha,recipe,source,model,state,
            tuple(reads),tuple(ev),ind,shared,decision,len(reads),source_bytes,bits,byte_count)

    if status!='ready':return finish(status)
    lineage=PhaseBindingScope(basis_sha,planes,max_atoms=32,max_expressions=128)
    expressions={}
    for key,(a,k,ratio,sh,q,packet,chart) in keys.items():
        if _pool is not None:_pool.guard()
        # One actual HKB read/Frame serialization per exact typed canonical
        # packet, even when separate local representations consume the source.
        if packet not in cache:
            if _pool is None:
                rc=Receipt(packet,body.read(packet));fw=rc.frame.wire()
                frame_sha=sha256(fw).hexdigest();size=len(fw)
            else:
                frame,frame_sha,size=_pool.get(packet);rc=Receipt(packet,frame)
            role=rc.roles;source_bytes+=len(packet)+size
            reads.append(ScopedPhaseRead(q,rc.frame.status,frame_sha,rc.frame.pins,role))
            cache[packet]=(rc,(q,frame_sha,size,role))
        rc,meta=cache[packet]
        # Independently validate the same exact Frame in this explicit chart.
        p,why,proof=_field(rc.frame,rc,a.request,a.spec.labels,a.spec.key,meta)
        if why is not None:return finish('unqualified_phase_source:'+why)
        valid=np.isfinite(p).all(-1);kk=np.asarray(k)
        if missing=='refuse' and ((kk>0)&~valid).any():return finish('missing_requested_facet')
        kk=np.where(valid,kk,0);cell=triangular_envelope(p,kk,engine='vectorized')
        wire=encode_triangle_wire(cell);cell=decode_triangle_wire(wire,engine='vectorized')
        lift=phase_image(cell,a.basis);arc=fractional_lifted_arc(lift,*ratio)
        # Only exact canonical query + chart + representation aliases share
        # one issued atom. Equal numerical phases do not imply correlation.
        token=lineage.observe(arc,q);expressions[key]=lineage.atom(token)
        ev.append(ScopedPhaseEvidence(tuple(names_by[key]),sh,chart,q,a.request.anchor,a.request.identity,
            a.basis.digest,k,tuple(map(int,kk)),ratio,wire,proof,
            (tuple(map(float,lift.lo)),tuple(map(float,lift.hi))),
            tuple(map(float,arc.center)),tuple(map(float,arc.radius)),cell.logical_bits))
        bits+=cell.logical_bits;byte_count+=len(wire)

    def expression(terms):
        e=lineage.identity()
        for name,coefficient in terms:
            atom=expressions[name_key[name]]
            for _ in range(abs(coefficient)):e=lineage.bind(e,atom,inverse=coefficient<0)
        return e

    q=expression(qt);c=expression(ct)
    i=resonance_bounds(lineage.evaluate(q),lineage.evaluate(c));s=lineage.resonance(q,c)
    ind=(i.lower,i.upper);shared=(s.lower,s.upper)
    source=_sha(dict(version='goa.scoped-phase-sources.v1',namespace=namespace,
                     reads=tuple((r.query_sha,r.status,r.frame_sha,r.pins,r.role)for r in reads)))
    model=_sha(dict(version='goa.scoped-phase-model.v1',recipe=recipe,bases=basis_sha,sources=source,
                    atoms=tuple(dict(names=a.names,scope=a.scope_sha,chart=a.chart,query=a.query_sha,anchor=a.anchor,
                        identity=a.identity,basis=a.basis_sha,requested=a.requested_depths,actual=a.actual_depths,ratio=a.ratio,
                        frame=a.source.frame_sha,pins=a.source.pins,role=a.source.role,wire=a.cell_packet.hex(),
                        lift=a.lift,center=a.center,radius=a.radius)for a in ev)))
    decision=_sha(dict(version='goa.scoped-phase-decision.v1',model=model,independent=ind,shared=shared))
    if _pool is not None:_pool.guard()
    return finish('current_explicit_multi_scope_expression',model,ind,shared,decision)


def verify_multi_scope_phase_expression(body,*,receipt,**request):
    if type(receipt)is not MultiScopePhaseExpression:return None
    now=issue_multi_scope_phase_expression(body,**request)
    return now if now.status=='current_explicit_multi_scope_expression'and now==receipt else None
