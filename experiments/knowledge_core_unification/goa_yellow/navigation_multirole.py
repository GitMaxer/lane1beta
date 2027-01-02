"""One exact independently replayed external 64D batch, many authorized roles.

Read-only current HKB, same scope, explicit role/source/value constraints.
Share candidate ordering only, never infer identity or promote facts. Each
completed role is an exact independently closed typed-slot alternative set.
"""
from dataclasses import dataclass,replace
from .navigation_screen import _producer,independent_scan,_identity,_Meter,_Limit,ScreenCost
from .navigation_read import CandidateEvidence
from .extraction import (GraphRequest,NavigationBatch,ExtractionBudget,extract_view,
                         verify_current_view,matches_direct_view_request,GraphView,_name)
from .law_catalog import MAX_WORK

class _Invalid(Exception):pass

@dataclass(frozen=True)
class RoleReadConstraint:
    role:str
    source_group:str|None=None
    object:str|None=None
    def __post_init__(self):
        if not _name(self.role) or len(self.role)>1024 or any(x is not None and (not _name(x) or len(x)>1024) for x in (self.source_group,self.object)):
            raise ValueError('explicit bounded role/source/object constraint required')

@dataclass(frozen=True)
class MultiRoleNavigationIntent:
    request:GraphRequest
    constraints:tuple[RoleReadConstraint,...]
    max_candidates:int=64
    max_seeds:int=8
    def __post_init__(self):
        q=self.request
        if (type(q)is not GraphRequest or q.subjects or not q.cue or q.depth!=1
            or type(self.constraints)is not tuple or not 1<=len(self.constraints)<=32
            or any(type(c)is not RoleReadConstraint for c in self.constraints)
            or tuple(c.role for c in self.constraints)!=q.roles):
            raise ValueError('explicit same-context 64D query and exact ordered distinct role menu required')
        if type(self.max_candidates)is not int or not 1<=self.max_candidates<=256 or type(self.max_seeds)is not int or not 1<=self.max_seeds<=16:
            raise ValueError('bounded candidate and seed limits required')

@dataclass(frozen=True)
class MultiRoleBudget:
    max_rows_per_role:int=256
    max_nodes_per_role:int=128
    max_total_rows:int=4096
    max_total_nodes:int=4096
    def __post_init__(self):
        if (any(type(x)is not int or x<0 for x in vars(self).values()) or self.max_rows_per_role>256
            or self.max_nodes_per_role>128 or self.max_total_rows>8192 or self.max_total_nodes>8192):
            raise ValueError('bounded role/union output limits required')

@dataclass(frozen=True)
class RoleNavigationRead:
    constraint:RoleReadConstraint
    status:str
    reason:str
    alternatives:tuple[CandidateEvidence,...]
    selected_batch_complete:bool
    invariant_values:tuple[str,...]
    role_domain_mismatch_subjects:tuple[str,...]
    identity_verified:bool=False
    execution_permitted:bool=False

@dataclass(frozen=True)
class MultiRoleNavigationRead:
    owner:str
    generation:str
    context:str
    status:str
    reason:str
    method:str
    role_reads:tuple[RoleNavigationRead,...]
    omitted_roles:tuple[str,...]
    geometry_hits:tuple
    qualified_subjects:int
    geometry_independently_verified:bool
    complete_geometry_batch:bool
    complete_all_roles:bool
    cost:ScreenCost
    geometry_work:int
    independent_geometry_work:int
    role_work:int
    identity_verified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    @property
    def work_units(self):return self.cost.work_units

def _shape(cap,seeds,roles,rows,nodes):
    return ExtractionBudget(max_work_units=cap,max_candidates=0,max_seeds=seeds,max_roles=roles,
        max_role_checks=cap,max_lookups=cap,max_rows=min(rows,cap),max_edges=min(rows,cap),max_nodes=min(nodes,cap+1))

def _read_status(alts):
    if not alts:return 'unresolved','no_qualified_navigation_candidates',()
    if any(a.status!='observed_alternative' for a in alts):return 'ambiguous_or_unresolved','at_least_one_candidate_not_resolved',()
    if len(alts)==1:return 'single_candidate_alternative','navigation_not_identity',()
    first=alts[0].values
    if all(a.values==first for a in alts):return 'invariant_over_selected','navigation_identity_remains_unknown',first
    return 'ambiguous','distinct_current_alternative_values',()

def _materialize_role(world,constraint,hits,edges,slots,m):
    m.pay('interpretation',len(edges)+len(slots));by_id={e.id:e for e in edges};by_slot={(s.subject,s.predicate):s for s in slots}
    role=world.schema[constraint.role];alts=[];mismatches=[]
    for hit in hits:
        m.pay('interpretation')
        s=by_slot.get((hit.subject,constraint.role));m.pay('interpretation',3*len(s.edge_ids) if s else 0)
        obs=tuple(by_id[e] for e in s.edge_ids) if s else ()
        matching=tuple(e for e in obs if constraint.source_group is None or e.source==constraint.source_group)
        subset=tuple(e for e in matching if constraint.object is None or e.object==constraint.object)
        m.pay('interpretation',len(subset)*(1+len(subset).bit_length()));values=tuple(sorted({e.object for e in subset}))
        if world.entities.get(hit.subject)!=role.domain:mismatches.append(hit.subject)
        if s is None or s.status=='truncated':status,why='unresolved','slot_not_closed'
        elif s.status=='conflict':status,why='conflict','functional_clash'
        elif s.status=='missing':status,why='unresolved','open_world_missing'
        elif not matching:status,why='unresolved','requested_source_not_observed'
        elif not subset:status,why='unresolved','requested_object_not_observed'
        else:status,why='observed_alternative','current_closed_slot'
        alts.append(CandidateEvidence(hit.subject,hit.zone,hit.score,status,why,values if status=='observed_alternative' else (),obs,tuple(e.id for e in matching)))
    m.pay('interpretation',len(alts));status,why,invariant=_read_status(alts)
    return RoleNavigationRead(constraint,status,why,tuple(alts),True,invariant,tuple(mismatches))

def _verify_projection(world,constraint,hits,edges,slots,result,m):
    """Separate semantic projection from independently current closed view.

    Reconstruct each authorized role across the exact geometry subject set,
    not producer source-filtered values or omitted rows. Combined view was
    independently current verified; per-role exact partition is checked here.
    """
    if type(result)is not RoleNavigationRead or result.constraint!=constraint or not result.selected_batch_complete or result.identity_verified or result.execution_permitted:
        raise _Invalid('role_projection_metadata_mismatch')
    role=world.schema[constraint.role];m.pay('interpretation',len(hits));subjects={h.subject for h in hits}
    m.pay('interpretation',len(slots));actual_slots={}
    for s in slots:
        if s.predicate!=constraint.role or s.subject not in subjects or s.subject in actual_slots or s.status=='truncated':
            raise _Invalid('role_projection_slot_mismatch')
        actual_slots[s.subject]=s
    m.pay('interpretation',len(hits));applicable={s for s in subjects if world.entities.get(s)==role.domain}
    if set(actual_slots)!=applicable:raise _Invalid('role_projection_slot_omission')
    m.pay('interpretation',len(edges));actual_edges={}
    for e in edges:
        if e.predicate!=constraint.role or e.subject not in applicable:raise _Invalid('role_projection_edge_mismatch')
        actual_edges.setdefault(e.subject,[]).append(e)
    expected=[];mismatches=[]
    for h in hits:
        rows=tuple(actual_edges.get(h.subject,()));slot=actual_slots.get(h.subject)
        m.pay('interpretation',1+4*len(rows))
        if slot is not None and tuple(e.id for e in rows)!=slot.edge_ids:raise _Invalid('role_projection_row_omission')
        all_values={e.object for e in rows}
        source_rows=tuple(e for e in rows if constraint.source_group is None or e.source==constraint.source_group)
        values={e.object for e in source_rows if constraint.object is None or e.object==constraint.object}
        m.pay('interpretation',len(values)*(1+len(values).bit_length()))
        if h.subject not in applicable:mismatches.append(h.subject);status,why='unresolved','slot_not_closed'
        elif role.functional and len(all_values)>1:status,why='conflict','functional_clash'
        elif not rows:status,why='unresolved','open_world_missing'
        elif not source_rows:status,why='unresolved','requested_source_not_observed'
        elif not values:status,why='unresolved','requested_object_not_observed'
        else:status,why='observed_alternative','current_closed_slot'
        expected.append(CandidateEvidence(h.subject,h.zone,h.score,status,why,tuple(sorted(values)) if status=='observed_alternative' else (),rows,tuple(e.id for e in source_rows)))
    m.pay('interpretation',len(expected));s,w,v=_read_status(expected)
    if (result.alternatives,result.status,result.reason,result.invariant_values,result.role_domain_mismatch_subjects)!=(tuple(expected),s,w,v,tuple(mismatches)):
        raise _Invalid('role_projection_result_mismatch')

def _partition_union(view,roles,m):
    # All rows/slots of independently current complete union must belong to
    # one exact requested role. Role labels are not inferred from similarity.
    m.pay('interpretation',len(roles));edges={r:[] for r in roles};slots={r:[] for r in roles}
    m.pay('interpretation',len(view.edges)+len(view.slots))
    for e in view.edges:
        if e.predicate not in edges:raise _Invalid('union_role_edge_not_authorized')
        edges[e.predicate].append(e)
    for s in view.slots:
        if s.predicate not in slots:raise _Invalid('union_role_slot_not_authorized')
        slots[s.predicate].append(s)
    return edges,slots

def read_multirole_navigation(binding,world,intent,navigation,*,budget,method='union',limits=MultiRoleBudget()):
    if type(intent)is not MultiRoleNavigationIntent or type(navigation)is not NavigationBatch or type(limits)is not MultiRoleBudget or method not in ('union','per_role'):
        raise ValueError('explicit multi-role current navigation and method required')
    if type(budget)is not int or not 0<=budget<=MAX_WORK:raise ValueError('bounded pooled work required')
    q=intent.request;m=_Meter(budget);scope=world.scope_versions.get(q.context,'');scan=None;geometry=independent=0;verified=False;roles=[];reserve=False
    def finish(status,reason):
        nonlocal verified,reserve
        if reserve:
            m.cap+=final_fee;m.pay('identity',final_fee);reserve=False
            if not _identity(binding,world,q,navigation,scope):verified=False;roles.clear();status,reason='refused','final_current_pin_mismatch'
        c=ScreenCost(**m.c);assert c.work_units<=budget
        completed={r.constraint.role for r in roles};omitted=tuple(r for r in q.roles if r not in completed)
        complete=verified and bool(scan and scan.complete_batch and scan.hits) and not omitted
        if complete:status='roles_complete';reason='shared_exact_geometry_current_typed_roles'
        return MultiRoleNavigationRead(q.owner,q.generation,q.context,status,reason,method,tuple(roles),omitted,
            scan.hits if scan and verified else (),scan.qualified if scan else 0,verified,bool(verified and scan and scan.complete_batch),complete,
            c,geometry,independent,c.work_units-geometry-independent)
    try:
        m.pay('identity',4)
        if not _identity(binding,world,q,navigation,scope):return finish('refused','stale_or_unbound_owner')
        final_fee=4+len(q.roles)
        if final_fee>m.remaining:raise _Limit('final_scope_pin_reserve')
        m.cap-=final_fee;reserve=True
        m.pay('identity',len(q.roles))
        if any(world.schema.get(r)is None for r in q.roles):raise _Invalid('unknown_authorized_role')
        try:scan=_producer(world,intent,navigation,m,False)
        finally:geometry=m.used
        try:replay=independent_scan(world,intent,navigation,m)
        finally:independent=m.used-geometry
        if (scan.hits,scan.qualified,scan.complete_batch,scan.scanned)!=(replay.hits,replay.qualified,replay.complete_batch,replay.scanned):
            return finish('refused','independent_candidate_set_mismatch')
        verified=True
        if not scan.complete_batch:return finish('unqualified','complete_geometry_batch_required')
        if not scan.hits:return finish('unresolved','no_qualified_navigation_candidates')
        hits=scan.hits;subjects=tuple(h.subject for h in hits);remaining_rows=limits.max_total_rows
        m.pay('interpretation',len(subjects));seen=set(subjects)
        if len(seen)>limits.max_total_nodes:raise _Limit('union_node_limit')
        if method=='union':
            req=replace(q,cue=(),subjects=subjects,active_zones=())
            def shape(cap):return _shape(cap,len(hits),len(q.roles),min(remaining_rows,limits.max_rows_per_role*len(q.roles)),limits.max_total_nodes)
            union=extract_view(world,req,shape(m.remaining),owner=q.owner);m.pay('extraction',union.cost.work_units)
            m.pay('interpretation',1+len(req.roles)+len(req.subjects))
            if not matches_direct_view_request(union,req,scope):raise _Invalid('combined_requested_view_mismatch')
            if not union.complete:return finish('deferred','combined_view_incomplete:'+union.reason)
            union=replace(union,seeds=hits)
            v=verify_current_view(world,union,shape(m.remaining),owner=q.owner);m.pay('verification',v.work_units)
            if not v.ok:return finish('refused_or_unresolved','combined_current_view:'+v.reason)
            by_edges,by_slots=_partition_union(union,q.roles,m)
        for constraint in intent.constraints:
            role=constraint.role
            if method=='union':
                m.pay('interpretation',len(by_edges[role])+len(by_slots[role]));edge=tuple(by_edges[role]);slots=tuple(by_slots[role])
                m.pay('interpretation',len(subjects)+len(edge));local_nodes=set(subjects)|{e.object for e in edge}
                if len(edge)>limits.max_rows_per_role or len(local_nodes)>limits.max_nodes_per_role:continue
            else:
                req=replace(q,roles=(role,),cue=(),subjects=subjects,active_zones=())
                def shape(cap):return _shape(cap,len(hits),1,min(remaining_rows,limits.max_rows_per_role),limits.max_nodes_per_role)
                view=extract_view(world,req,shape(m.remaining),owner=q.owner);m.pay('extraction',view.cost.work_units)
                m.pay('interpretation',1+len(req.roles)+len(req.subjects))
                if not matches_direct_view_request(view,req,scope):raise _Invalid('role_requested_view_mismatch')
                if not view.complete:continue
                view=replace(view,seeds=hits)
                v=verify_current_view(world,view,shape(m.remaining),owner=q.owner);m.pay('verification',v.work_units)
                if not v.ok:
                    if v.reason.endswith('budget'):continue
                    raise _Invalid('role_current_view:'+v.reason)
                edge,slots=view.edges,view.slots
                m.pay('interpretation',len(edge));new_nodes={e.object for e in edge}-seen
                if len(seen)+len(new_nodes)>limits.max_total_nodes:continue
                seen.update(new_nodes);remaining_rows-=len(edge)
            result=_materialize_role(world,constraint,hits,edge,slots,m)
            _verify_projection(world,constraint,hits,edge,slots,result,m)
            roles.append(result)
        return finish('roles_incomplete','one_or_more_authorized_roles_not_closed')
    except _Limit as e:return finish('roles_incomplete' if roles else 'deferred',str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        roles.clear();return finish('refused',str(e))
