"""Actual typed current source atoms, local phase lineage, no native authority."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode
from .current_facet_scope import _CurrentFacetScope
from .current_phase_image import PhaseBasis,phase_image
from .triangular_facet_geometry import triangular_envelope
from .triangular_facet_wire import encode_triangle_wire,decode_triangle_wire
from .phase_fractional_geometry import fractional_lifted_arc,_ratio
from .phase_lineage import PhaseBindingScope
from .phase_arc_geometry import resonance_bounds

@dataclass(frozen=True)
class PhaseSourceAtom:
    name:str
    request:object
    depths:tuple
    ratio:tuple=(1,1)

@dataclass(frozen=True)
class PhaseSourceEvidence:
    names:tuple
    query_sha:str
    anchor:str
    identity:str
    requested_depths:tuple
    actual_depths:tuple
    ratio:tuple
    cell_packet:bytes
    source:object
    logical_bits:int
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class CurrentPhaseExpression:
    namespace:str
    recipe_sha:str
    model_sha:str|None
    status:str
    atoms:tuple
    independent_score:tuple|None
    shared_score:tuple|None
    binding_sha:str|None
    source_calls:int
    source_bytes:int
    unique_coordinate_bits:int
    coordinate_wire_bytes:int
    execution_permitted:bool=field(default=False,init=False)

def _terms(terms,names):
    if type(terms)is not tuple or not 1<=len(terms)<=16:raise ValueError('bounded explicit phase expression')
    if any(type(t)is not tuple or len(t)!=2 or type(t[0])is not str or t[0]not in names or type(t[1])is not int or not 1<=abs(t[1])<=16 for t in terms)or sum(abs(k)for _,k in terms)>16:raise ValueError('bounded signed phase terms')
    return terms

def issue_current_phase_expression(body,*,namespace,spec,basis,atoms,query_terms,candidate_terms,missing='free',max_reads=128):
    if type(basis)is not PhaseBasis or basis.matrix.shape[1]!=2*len(spec.labels):raise ValueError('compatible explicit phase basis')
    if type(atoms)is not tuple or not 1<=len(atoms)<=32 or any(type(a)is not PhaseSourceAtom or type(a.name)is not str or not 1<=len(a.name)<=128 for a in atoms)or len({a.name for a in atoms})!=len(atoms)or missing not in ('free','refuse'):raise ValueError('bounded typed source atoms')
    names={a.name for a in atoms};qt=_terms(query_terms,names);ct=_terms(candidate_terms,names)
    if {n for n,_ in (*qt,*ct)}!=names:raise ValueError('only explicitly used phase atoms')
    prepared=[]
    for a in atoms:
        k=np.asarray(a.depths)
        if k.shape!=(len(spec.labels),)or k.dtype.kind not in 'iu' or (k<0).any()or(k>16).any()or type(a.ratio)is not tuple or len(a.ratio)!=2:raise ValueError('bounded explicit source atom geometry')
        prepared.append((a,tuple(map(int,k)),_ratio(*a.ratio)))
    refs=tuple(a.request for a in atoms)
    # refs may include explicit canonical aliases; single candidate exists
    # only to satisfy existing source scope inventory constructor.
    scope=_CurrentFacetScope(body,namespace,spec,refs,(refs[0],),max_reads)
    declared=tuple((a.name,scope.ref_wire(a.request),k,ratio)for a,k,ratio in prepared)
    recipe=sha256(encode(dict(version='goa.current-phase-expression.v1',namespace=namespace,chart=spec.key,scope=spec.scope,context=spec.context,time=spec.time,labels=spec.labels,
        basis=basis.digest,atoms=declared,query=qt,candidate=ct,missing=missing))).hexdigest()
    ev=[];bits=bytes_=0
    def finish(status,model=None,ind=None,shared=None,bind=None):
        return CurrentPhaseExpression(namespace,recipe,model,status,tuple(ev),ind,shared,bind,scope.source_calls,scope.source_bytes,bits,bytes_)
    if scope.status!='ready':return finish(scope.status)
    # Aliases share only identical canonical source and representation.
    # Contradictory precision/ratio for same canonical source refused,
    # before any source read (no accidental correlation across recipes).
    keys={};names_by={};name_packet={}
    for a,k,ratio in prepared:
        pk=scope.packets[a.request];definition=(k,ratio)
        if pk in keys and keys[pk]!=definition:raise ValueError('conflicting representation for same current source')
        keys[pk]=definition;names_by.setdefault(pk,[]).append(a.name);name_packet[a.name]=pk
    if sum(2*sum(k)for k,ratio in keys.values())>8192:raise ValueError('aggregate phase source precision cap')
    def term_map(terms):
        out={}
        for name,k in terms:pk=name_packet[name];out[pk]=out.get(pk,0)+k
        return out
    qm=term_map(qt);cm=term_map(ct)
    if any(abs(qm.get(pk,0)-cm.get(pk,0))>16 for pk in set(qm)|set(cm)):raise ValueError('bounded phase difference multiplicity')
    lineage=PhaseBindingScope(basis.digest,len(basis.bias),max_atoms=32,max_expressions=128);expressions={};by_packet={}
    for a,k,ratio in prepared:
        pk=scope.packets[a.request]
        if pk not in by_packet:
            p,why,proof=scope.current(a.request)
            if why is not None:return finish('unqualified_phase_source:'+why)
            valid=np.isfinite(p).all(-1);kk=np.asarray(k)
            if missing=='refuse' and ((kk>0)&~valid).any():return finish('missing_requested_facet')
            kk=np.where(valid,kk,0);cell=triangular_envelope(p,kk,engine='vectorized');wire=encode_triangle_wire(cell);cell=decode_triangle_wire(wire,engine='vectorized')
            arc=fractional_lifted_arc(phase_image(cell,basis),*ratio)
            token=lineage.observe(arc,scope.ref_wire(a.request)[2]);expr=lineage.atom(token);by_packet[pk]=expr
            ev.append(PhaseSourceEvidence(tuple(names_by[pk]),scope.ref_wire(a.request)[2],a.request.anchor,a.request.identity,k,tuple(map(int,kk)),ratio,wire,proof,cell.logical_bits))
            bits+=cell.logical_bits;bytes_+=len(wire)
        expressions[a.name]=by_packet[pk]
    def expression(terms):
        e=lineage.identity()
        for name,coefficient in terms:
            for _ in range(abs(coefficient)):e=lineage.bind(e,expressions[name],inverse=coefficient<0)
        return e
    q=expression(qt);c=expression(ct)
    i=resonance_bounds(lineage.evaluate(q),lineage.evaluate(c));s=lineage.resonance(q,c)
    ind=(i.lower,i.upper);shared=(s.lower,s.upper)
    model=sha256(encode(dict(version='goa.current-phase-expression-model.v1',recipe=recipe,atoms=tuple(dict(names=a.names,query=a.query_sha,
        anchor=a.anchor,identity=a.identity,frame=a.source.frame_sha,pins=a.source.pins,role=a.source.role,requested=a.requested_depths,actual=a.actual_depths,ratio=a.ratio,wire=a.cell_packet.hex())for a in ev)))).hexdigest()
    binding=sha256(encode(dict(version='goa.current-phase-expression-decision.v1',model=model,independent=ind,shared=shared))).hexdigest()
    return finish('current_explicit_expression',model,ind,shared,binding)

def verify_current_phase_expression(body,*,receipt,**request):
    if type(receipt)is not CurrentPhaseExpression:return None
    now=issue_current_phase_expression(body,**request)
    return now if now.status=='current_explicit_expression'and now==receipt else None
