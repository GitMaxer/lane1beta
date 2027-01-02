"""Exact depth-one finite declared observed slot intake, detached opt-in.

No navigation, generic BFS or role inference. The known typed PatternIntent
enumerates a complete finite Cartesian declaration of requested *outgoing
slots* (not the universe of HKB facts). Construct canonical EdgeRef once;
independent actual raw re-read checks every field, source, role, owner pin,
slot closure and declaration membership before ordinary dual projections.
"""
from dataclasses import dataclass
from .extraction import EdgeRef,SlotEvidence,_name
from .observed_conjunctive import (PatternIntent,PatternVariable,PatternAtom,PatternBudget,PatternCost,_current,_Limit,_Invalid,_Meter)
from .law_catalog import MAX_WORK

@dataclass(frozen=True)
class CompactRoleView:
    role:str
    slots:tuple[SlotEvidence,...]
    edges:tuple[EdgeRef,...]

@dataclass(frozen=True)
class CompactIntake:
    owner:str
    generation:str
    context:str
    scope_version:str
    views:tuple[CompactRoleView,...]

@dataclass(frozen=True)
class IntakeVerification:
    ok:bool
    reason:str
    work_units:int


def _types(binding,w,i,m,stage):
    m.pay(stage,4)
    if not _current(binding,w,i):raise _Invalid('stale_or_unbound_scope')
    gl=binding.read_fn.__globals__;F=gl.get('Fact');R=gl.get('Role')
    if type(F)is not type or type(R)is not type:raise _Invalid('nonexact_HKB_component_types')
    return F,R


def _validate_declaration(i,m,stage):
    if type(i)is not PatternIntent or type(i.variables)is not tuple or not 1<=len(i.variables)<=6 or type(i.atoms)is not tuple or not 1<=len(i.atoms)<=8:raise _Invalid('compact_explicit_depth_one_grammar')
    m.pay(stage,len(i.variables)+len(i.atoms))
    for v in i.variables:
        if type(v)is not PatternVariable or type(v.subjects)is not tuple or not 1<=len(v.subjects)<=128:raise _Invalid('compact_variable_shape')
        m.pay(stage,len(v.subjects));PatternVariable(v.name,v.kind,v.subjects)
    for atom in i.atoms:
        if type(atom)is not PatternAtom:raise _Invalid('compact_atom_shape')
        PatternAtom(atom.left,atom.role,atom.right,atom.source_group)
    PatternIntent(i.owner,i.generation,i.context,i.scope_version,i.variables,i.atoms,i.strict_singleton)

def _producer_requests(w,i,b,m,R):
    """Use explicit finite grammar, no outgoing graph reachability needed."""
    m.pay('identity',len(i.variables)+len(i.atoms));variables={v.name:v for v in i.variables};roles={};requests={}
    for v in i.variables:
        m.pay('identity',len(v.subjects))
        if any(w.entities.get(x)!=v.kind for x in v.subjects):raise _Invalid('unknown_or_ill_typed_domain_member')
    slots=0
    for a in i.atoms:
        m.pay('identity')
        r=w.schema.get(a.role)
        if r is not None and type(r)is not R:raise _Invalid('nonexact_HKB_Role_type')
        if r is None or r.name!=a.role or type(r.functional)is not bool or (r.domain,r.target)!=(variables[a.left].kind,variables[a.right].kind):raise _Invalid('unknown_or_ill_typed_atom')
        roles[a.role]=r;seen=requests.setdefault(a.role,{})
        for x in variables[a.left].subjects:
            m.pay('identity')
            if x not in seen:
                slots+=1
                if slots>b.max_slots:raise _Limit('slot_limit')
                seen[x]=None
    return variables,roles,requests


def _produce(binding,w,i,b,m):
    if type(i)is not PatternIntent or type(b)is not PatternBudget:raise _Invalid('compact_explicit_depth_one_grammar')
    _validate_declaration(i,m,'identity');F,R=_types(binding,w,i,m,'identity');variables,roles,requests=_producer_requests(w,i,b,m,R)
    views=[];total=0;nodes=set();all_ids=set()
    for pred,subjects in requests.items():
        role=roles[pred];slots=[];edges=[]
        for subject in subjects:
            m.pay('extraction') # declared typed subject/slot bookkeeping
            nodes.add(subject)
            if len(nodes)>b.max_nodes:raise _Limit('node_limit')
            m.pay('extraction');rows=w.lookup(i.context,subject,pred)
            if type(rows)is not tuple:raise _Invalid('noncanonical_current_slot')
            n=len(rows)
            if n>b.max_rows_per_slot or total+n>b.max_rows:raise _Limit('row_limit')
            if m.rem<n:raise _Limit('work_budget')
            ids=[];values=set();previous=None
            for row in rows:
                m.pay('extraction') # actual attempted row
                if type(row)is not F:raise _Invalid('nonexact_HKB_Fact_type')
                if (row.scope,row.subject,row.role,row.origin)!=(i.context,subject,pred,'observation') or not all(map(_name,(row.key,row.obj,row.source))) or w.entities.get(row.obj)!=role.target or w.records.get(row.key)is not row:raise _Invalid('noncanonical_current_observation')
                e=EdgeRef(row.key,subject,pred,row.obj,i.context,row.source,i.generation,1,'observation',role.functional,i.scope_version)
                if previous is not None and e.id<=previous or e.id in all_ids:raise _Invalid('noncanonical_current_record_or_order')
                previous=e.id;all_ids.add(e.id);nodes.add(e.object)
                if len(nodes)>b.max_nodes:raise _Limit('node_limit')
                edges.append(e);ids.append(e.id);values.add(e.object);total+=1
            status='missing' if not ids else 'conflict' if role.functional and len(values)>1 else 'observed'
            slots.append(SlotEvidence(subject,pred,role.functional,status,tuple(ids)))
        m.pay('projection')
        views.append(CompactRoleView(pred,tuple(slots),tuple(edges)))
    return CompactIntake(i.owner,i.generation,i.context,i.scope_version,tuple(views)),variables,roles


def _verify(binding,w,i,b,receipt,m):
    """Independent exact declared-role and subject-order replay. No producer
    key maps/status/row hashes or reconstructed duplicate EdgeRef trusted.
    Raw HKB index is read again, all fields matched to requested current refs.
    """
    _validate_declaration(i,m,'verification');F,R=_types(binding,w,i,m,'verification')
    if type(receipt)is not CompactIntake or any(type(x)is not str for x in (receipt.owner,receipt.generation,receipt.context,receipt.scope_version)) or (receipt.owner,receipt.generation,receipt.context,receipt.scope_version)!=(i.owner,i.generation,i.context,i.scope_version) or type(receipt.views)is not tuple or len(receipt.views)>len(i.atoms):raise _Invalid('compact_requested_intake_binding')
    # Derive inventory separately from actual caller declarations. Iteration
    # over atoms is bounded; exact role occurrence order first appearances.
    variables={v.name:v for v in i.variables};m.pay('verification',len(variables));role_order=[];subject_order={};role_objects={};count=0
    for v in i.variables:
        m.pay('verification',len(v.subjects))
        if any(w.entities.get(x)!=v.kind for x in v.subjects):raise _Invalid('unknown_or_ill_typed_domain_member')
    for atom in i.atoms:
        m.pay('verification');r=w.schema.get(atom.role)
        if r is not None and type(r)is not R:raise _Invalid('nonexact_HKB_Role_type')
        if r is None or r.name!=atom.role or type(r.functional)is not bool or r.domain!=variables[atom.left].kind or r.target!=variables[atom.right].kind:raise _Invalid('unknown_or_ill_typed_atom')
        role_objects[atom.role]=r
        if atom.role not in subject_order:role_order.append(atom.role);subject_order[atom.role]=[]
        # Separate ordered membership set for efficient exact pair coverage.
        seq=subject_order[atom.role];seen=set(seq);m.pay('verification',len(seq))
        for subject in variables[atom.left].subjects:
            m.pay('verification')
            if subject not in seen:
                count+=1
                if count>b.max_slots:raise _Limit('slot_limit')
                seen.add(subject);seq.append(subject)
    if len(role_order)!=len(receipt.views):raise _Invalid('omitted_or_extra_role_view')
    nodes=set();all_ids=set();total=0
    for role,view in zip(role_order,receipt.views):
        m.pay('verification');expected=subject_order[role];r=role_objects[role]
        if type(view)is not CompactRoleView or type(view.role)is not str or view.role!=role or type(view.slots)is not tuple or len(view.slots)!=len(expected) or type(view.edges)is not tuple or len(view.edges)>b.max_rows-total:raise _Invalid('compact_slot_or_row_inventory_shape')
        index=0
        for subject,slot in zip(expected,view.slots):
            m.pay('verification') # validates requested key, slot shape/status
            if type(slot)is not SlotEvidence or any(type(x)is not str for x in (slot.subject,slot.predicate,slot.status)) or slot.subject!=subject or slot.predicate!=role or type(slot.functional)is not bool or slot.functional!=r.functional or type(slot.edge_ids)is not tuple:raise _Invalid('compact_requested_slot_mismatch')
            nodes.add(subject)
            if len(nodes)>b.max_nodes:raise _Limit('node_limit')
            m.pay('verification');raw=w.lookup(i.context,subject,role)
            if type(raw)is not tuple:raise _Invalid('noncanonical_current_slot')
            n=len(raw)
            if n>b.max_rows_per_slot or total+n>b.max_rows:raise _Limit('row_limit')
            if len(slot.edge_ids)!=n or index+n>len(view.edges):raise _Invalid('compact_slot_cardinality_mismatch')
            if m.rem<n:raise _Limit('work_budget')
            first_value=None;multiple=False;previous=None
            for j,row in enumerate(raw):
                m.pay('verification');edge=view.edges[index+j]
                # Independent comparisons of raw current actual immutable
                # observation and every EdgeRef field, no producer _edge.
                if type(row)is not F:raise _Invalid('nonexact_HKB_Fact_type')
                if (not _name(row.key) or not _name(row.obj) or not _name(row.source) or row.scope!=i.context or row.subject!=subject or row.role!=role or row.origin!='observation' or w.entities.get(row.obj)!=r.target or w.records.get(row.key)is not row or previous is not None and row.key<=previous or row.key in all_ids):raise _Invalid('compact_noncanonical_current_row')
                if (type(edge)is not EdgeRef or type(slot.edge_ids[j])is not str or any(type(x)is not str for x in (edge.id,edge.subject,edge.predicate,edge.object,edge.context,edge.source,edge.version,edge.status,edge.scope_version)) or slot.edge_ids[j]!=row.key or (edge.id,edge.subject,edge.predicate,edge.object,edge.context,edge.source,edge.version,edge.status,edge.scope_version)!=(row.key,subject,role,row.obj,i.context,row.source,i.generation,'observation',i.scope_version) or type(edge.functional)is not bool or edge.functional!=r.functional or type(edge.polarity)is not int or edge.polarity!=1):raise _Invalid('compact_raw_provenance_mismatch')
                previous=row.key;all_ids.add(row.key);nodes.add(row.obj)
                if len(nodes)>b.max_nodes:raise _Limit('node_limit')
                if first_value is None:first_value=row.obj
                elif row.obj!=first_value:multiple=True
            state='missing' if n==0 else 'conflict' if r.functional and multiple else 'observed'
            if slot.status!=state:raise _Invalid('compact_slot_conflict_or_missing_mismatch')
            index+=n;total+=n
        if index!=len(view.edges):raise _Invalid('compact_unreferenced_or_extra_edge')
    _types(binding,w,i,m,'verification')


def _slots_compact(binding,w,i,b,m):
    """Internal explicitly requested opt-in. The existing independent relation
    projection/count/witness operators run unchanged on the closed role views.
    No result or partial transport returned if any slot fails qualification.
    """
    receipt,variables,roles=_produce(binding,w,i,b,m)
    _verify(binding,w,i,b,receipt,m)
    return receipt.views,variables,roles


def verify_compact_intake(binding,w,i,receipt,*,budget,limits=PatternBudget()):
    """External replay never trusts a previous success boolean or receipt.
    Does not authenticate complete hidden owner index; exact local boundary.
    """
    if type(budget)is not int or not 0<=budget<=MAX_WORK or type(i)is not PatternIntent or type(limits)is not PatternBudget:raise ValueError('explicit bounded compact verification required')
    m=_Meter(budget)
    try:
        _verify(binding,w,i,limits,receipt,m);return IntakeVerification(True,'independently_replayed_requested_current_slots',m.work)
    except (_Limit,_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:return IntakeVerification(False,str(e),m.work)
