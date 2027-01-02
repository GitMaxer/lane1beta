"""Explicit current-HKB multi-scope observed-slot comparison.

Named subjects are supplied by caller, never inferred. Each scope independently
closed and verified under its exact current scope pin. No scope union of facts,
temporal precedence, negative inference, cross-context truth or HKB write.
"""
from dataclasses import dataclass
from .extraction import GraphRequest,ExtractionBudget,extract_view,verify_current_view,matches_direct_view_request,EdgeRef,_name
from .hkb_direct import HKBReadBinding,PINNED_CORE_SHA256,_binding_current
from .law_catalog import MAX_WORK

class _Limit(Exception):pass
class _Invalid(Exception):pass

@dataclass(frozen=True)
class ScopeRoleConstraint:
    role:str
    source_group:str|None=None
    object:str|None=None
    def __post_init__(self):
        if not _name(self.role) or len(self.role)>1024 or any(x is not None and (not _name(x) or len(x)>1024) for x in (self.source_group,self.object)):
            raise ValueError('explicit bounded typed role/source/object constraint required')

@dataclass(frozen=True)
class ScopeReadSpec:
    context:str
    scope_version:str
    constraints:tuple[ScopeRoleConstraint,...]
    def __post_init__(self):
        if (not _name(self.context) or len(self.context)>1024 or type(self.scope_version)is not str or len(self.scope_version)>128
            or type(self.constraints)is not tuple or not 1<=len(self.constraints)<=32
            or any(type(c)is not ScopeRoleConstraint for c in self.constraints)
            or len({c.role for c in self.constraints})!=len(self.constraints)):
            raise ValueError('exact scope pin and ordered distinct authorized role menu required')

@dataclass(frozen=True)
class ContextComparisonIntent:
    owner:str
    generation:str
    subjects:tuple[str,...]
    scopes:tuple[ScopeReadSpec,...]
    def __post_init__(self):
        if (not _name(self.owner) or not _name(self.generation) or len(self.owner)>1024 or len(self.generation)>128
            or type(self.subjects)is not tuple or not 1<=len(self.subjects)<=32
            or any(not _name(s) or len(s)>1024 for s in self.subjects)
            or len(set(self.subjects))!=len(self.subjects)
            or type(self.scopes)is not tuple or not 1<=len(self.scopes)<=32
            or any(type(s)is not ScopeReadSpec for s in self.scopes)
            or len({s.context for s in self.scopes})!=len(self.scopes)):
            raise ValueError('explicit bounded named subject and exact distinct scope menus required')

@dataclass(frozen=True)
class ContextComparisonBudget:
    max_scopes:int=16
    max_subjects:int=16
    max_roles_per_scope:int=16
    max_requested_slots:int=2048
    max_rows_per_slot:int=256
    max_rows_per_scope:int=1024
    max_total_rows:int=8192
    max_nodes_per_scope:int=1024
    max_comparison_entries:int=4096
    max_pairs:int=4096
    def __post_init__(self):
        if (any(type(x)is not int or x<0 for x in vars(self).values()) or self.max_scopes>32 or self.max_subjects>32
            or self.max_roles_per_scope>32 or self.max_requested_slots>8192 or self.max_rows_per_slot>1024
            or self.max_rows_per_scope>4096 or self.max_total_rows>32768 or self.max_nodes_per_scope>8192
            or self.max_comparison_entries>16384 or self.max_pairs>16384):
            raise ValueError('bounded multi-context output limits required')

@dataclass(frozen=True)
class ContextCost:
    identity:int=0
    menu:int=0
    extraction:int=0
    verification:int=0
    projection:int=0
    comparison:int=0
    @property
    def work_units(self):return sum(vars(self).values())

class _Meter:
    def __init__(self,cap):self.cap=cap;self.c={k:0 for k in vars(ContextCost())};self.used=0
    def pay(self,k,n=1):
        if self.used+n>self.cap:raise _Limit('context_comparison_work_limit')
        self.used+=n;self.c[k]+=n
    @property
    def rem(self):return self.cap-self.used

@dataclass(frozen=True)
class ContextSlotResult:
    context:str
    scope_version:str
    subject:str
    constraint:ScopeRoleConstraint
    status:str
    values:tuple[str,...]
    selected_source_groups:tuple[str,...]
    current_source_groups:tuple[str,...]
    current_edges:tuple[EdgeRef,...]
    qualified:bool
    scope_current:bool

@dataclass(frozen=True)
class ContextPairComparison:
    left_context:str
    right_context:str
    status:str
    common_values:tuple[str,...]=()
    left_only:tuple[str,...]=()
    right_only:tuple[str,...]=()
    source_groups_equal:bool|None=None
    source_only_difference:bool=False

@dataclass(frozen=True)
class ContextValueGroup:
    values:tuple[str,...]
    contexts:tuple[str,...]

@dataclass(frozen=True)
class SlotContextComparison:
    subject:str
    constraint:ScopeRoleConstraint
    entries:tuple[ContextSlotResult,...]
    pairs:tuple[ContextPairComparison,...]
    observed_value_groups:tuple[ContextValueGroup,...]
    status:str
    all_requested_slots_qualified:bool
    all_requested_observed:bool

@dataclass(frozen=True)
class ScopePinStatus:
    context:str
    requested_scope_version:str
    current_scope_version:str|None
    status:str

@dataclass(frozen=True)
class ContextComparisonResult:
    owner:str
    generation:str
    status:str
    reason:str
    method:str
    scope_statuses:tuple[ScopePinStatus,...]
    slots:tuple[ContextSlotResult,...]
    comparisons:tuple[SlotContextComparison,...]
    omitted_comparison_keys:tuple[tuple[str,ScopeRoleConstraint],...]
    complete_all_slots:bool
    comparison_complete:bool
    final_owner_pin_verified:bool
    all_requested_scope_pins_current:bool
    cost:ContextCost
    identity_inferred:bool=False
    cross_scope_truth:bool=False
    temporal_order_inferred:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    @property
    def work_units(self):return self.cost.work_units

def _owner_current(binding,world,intent):
    return (type(binding)is HKBReadBinding and binding.source_sha256==PINNED_CORE_SHA256
        and type(world)is binding.map_type and _binding_current(binding) and world.version==intent.generation)

def _empty(spec,subject,constraint,status,scope_current,qualified=False):
    return ContextSlotResult(spec.context,spec.scope_version,subject,constraint,status,(),(),(),(),qualified,scope_current)

def _shape(cap,subjects,roles,rows,nodes):
    return ExtractionBudget(max_work_units=cap,max_candidates=0,max_seeds=len(subjects),max_roles=len(roles),
        max_role_checks=cap,max_lookups=cap,max_rows=min(rows,cap),max_edges=min(rows,cap),max_nodes=min(nodes,cap+1))

def _materialize(spec,subject,constraint,slot,rows,m):
    m.pay('projection',3*len(rows))
    matching=tuple(e for e in rows if constraint.source_group is None or e.source==constraint.source_group)
    subset=tuple(e for e in matching if constraint.object is None or e.object==constraint.object)
    m.pay('projection',len(rows)*(1+len(rows).bit_length())+2*len(subset)*(1+len(subset).bit_length()))
    all_sources=tuple(sorted({e.source for e in rows}))
    if slot.status=='conflict':status='conflict'
    elif slot.status=='missing':status='missing'
    elif slot.status!='observed':raise _Invalid('nonclosed_projected_slot')
    elif not matching:status='source_absent'
    elif not subset:status='object_absent'
    else:status='observed'
    values=tuple(sorted({e.object for e in subset})) if status=='observed' else ()
    sources=tuple(sorted({e.source for e in subset})) if status=='observed' else ()
    return ContextSlotResult(spec.context,spec.scope_version,subject,constraint,status,values,sources,all_sources,rows,True,True)

def _verify_projection(world,spec,subject,constraint,slot,actual_rows,result,m):
    """Separate semantic projection of independently exact current view."""
    role=world.schema[constraint.role];m.pay('projection',1+5*len(actual_rows))
    if (slot.subject,slot.predicate)!=(subject,constraint.role) or tuple(e.id for e in actual_rows)!=slot.edge_ids:
        raise _Invalid('projected_slot_or_rows_omitted')
    if any((e.context,e.scope_version,e.subject,e.predicate)!=(spec.context,spec.scope_version,subject,constraint.role) for e in actual_rows):
        raise _Invalid('projected_cross_scope_row')
    values={e.object for e in actual_rows};source_rows=[e for e in actual_rows if constraint.source_group is None or e.source==constraint.source_group]
    filtered=[e for e in source_rows if constraint.object is None or e.object==constraint.object]
    if role.functional and len(values)>1:status='conflict'
    elif not actual_rows:status='missing'
    elif not source_rows:status='source_absent'
    elif not filtered:status='object_absent'
    else:status='observed'
    m.pay('projection',len(actual_rows)*(1+len(actual_rows).bit_length())+2*len(filtered)*(1+len(filtered).bit_length()))
    expected=ContextSlotResult(spec.context,spec.scope_version,subject,constraint,status,
        tuple(sorted({e.object for e in filtered})) if status=='observed' else (),
        tuple(sorted({e.source for e in filtered})) if status=='observed' else (),
        tuple(sorted({e.source for e in actual_rows})),tuple(actual_rows),True,True)
    if result!=expected:raise _Invalid('projected_context_result_mismatch')

def _pair(left,right,m):
    m.pay('comparison',1+len(left.values)+len(right.values)+len(left.selected_source_groups)+len(right.selected_source_groups))
    if not left.qualified or not right.qualified:return ContextPairComparison(left.context,right.context,'comparison_incomplete')
    if 'conflict' in (left.status,right.status):return ContextPairComparison(left.context,right.context,'conflict_present')
    if left.status!='observed' or right.status!='observed':return ContextPairComparison(left.context,right.context,'unresolved_observations')
    a=set(left.values);b=set(right.values);same=a==b;sources=left.selected_source_groups==right.selected_source_groups
    m.pay('comparison',(len(a)+len(b))*(1+(len(a)+len(b)).bit_length()))
    return ContextPairComparison(left.context,right.context,'observed_values_agree' if same else 'observed_values_differ',
            tuple(sorted(a&b)),tuple(sorted(a-b)),tuple(sorted(b-a)),sources,same and not sources)

def _verify_comparison(intent,slot_results,requested_by_context,scope_states,result,m):
    """Independent set-based comparison projection; no evidence merge."""
    requested=[];expected=[]
    for spec in intent.scopes:
        m.pay('comparison')
        if result.constraint in requested_by_context[spec.context]:
            value=slot_results[(spec.context,result.subject,result.constraint)];requested.append(value);expected.append(value)
        else:expected.append(_empty(spec,result.subject,result.constraint,'not_requested',scope_states[spec.context]=='current'))
    if result.entries!=tuple(expected):raise _Invalid('comparison_context_entry_omission')
    pairs=[];groups={}
    for left_index,a in enumerate(requested):
        m.pay('comparison',1+len(a.values))
        if a.qualified and a.status=='observed':groups.setdefault(a.values,[]).append(a.context)
        for b in requested[left_index+1:]:
            m.pay('comparison',1+len(a.values)+len(b.values)+len(a.selected_source_groups)+len(b.selected_source_groups))
            if not (a.qualified and b.qualified):pair=ContextPairComparison(a.context,b.context,'comparison_incomplete')
            elif a.status=='conflict' or b.status=='conflict':pair=ContextPairComparison(a.context,b.context,'conflict_present')
            elif a.status!='observed' or b.status!='observed':pair=ContextPairComparison(a.context,b.context,'unresolved_observations')
            else:
                x,y=set(a.values),set(b.values);same=x==y;source_same=set(a.selected_source_groups)==set(b.selected_source_groups)
                m.pay('comparison',(len(x)+len(y))*(1+(len(x)+len(y)).bit_length()))
                pair=ContextPairComparison(a.context,b.context,'observed_values_agree' if same else 'observed_values_differ',
                    tuple(sorted(x.intersection(y))),tuple(sorted(x.difference(y))),tuple(sorted(y.difference(x))),source_same,same and not source_same)
            pairs.append(pair)
    m.pay('comparison',len(groups)*(1+len(groups).bit_length()))
    expected_groups=tuple(ContextValueGroup(k,tuple(v)) for k,v in sorted(groups.items()))
    allq=all(e.qualified for e in requested);allo=all(e.qualified and e.status=='observed' for e in requested)
    if len(requested)<2:status='single_context_only'
    elif not allq:status='comparison_incomplete'
    elif any(e.status=='conflict' for e in requested):status='conflict_present'
    elif not allo:status='unresolved_observations'
    else:status='observed_values_agree' if len(groups)==1 else 'observed_values_differ'
    if (result.pairs,result.observed_value_groups,result.status,result.all_requested_slots_qualified,result.all_requested_observed)!=(tuple(pairs),expected_groups,status,allq,allo):
        raise _Invalid('comparison_pair_or_observed_group_mismatch')

def read_context_comparison(binding,world,intent,*,budget,method='scope_union',limits=ContextComparisonBudget()):
    return _read_context_comparison_impl(binding,world,intent,budget=budget,method=method,limits=limits,emit_comparisons=True)

def _read_context_slots(binding,world,intent,*,budget,method='scope_union',limits=ContextComparisonBudget()):
    # Same actual current slot extraction/projection and final pins, no
    # pairwise output requirement. Private same-call compact reader input.
    return _read_context_comparison_impl(binding,world,intent,budget=budget,method=method,limits=limits,emit_comparisons=False)

def _read_context_comparison_impl(binding,world,intent,*,budget,method,limits,emit_comparisons):
    if type(intent)is not ContextComparisonIntent or type(limits)is not ContextComparisonBudget or method not in ('scope_union','scope_union_reserved','role_batch','per_slot'):
        raise ValueError('explicit bounded named context/role comparison required')
    if type(budget)is not int or not 0<=budget<=MAX_WORK:raise ValueError('bounded pooled work required')
    if (len(intent.scopes)>limits.max_scopes or len(intent.subjects)>limits.max_subjects
        or any(len(s.constraints)>limits.max_roles_per_scope for s in intent.scopes)
        or len(intent.subjects)*sum(len(s.constraints) for s in intent.scopes)>limits.max_requested_slots):
        raise ValueError('requested context/role/subject slots exceed explicit limits')
    m=_Meter(budget);scope_states={};slot_results={};ordered_slots=[];comparison_keys=[];comparisons=[];reserve=False;current_pins={};current_versions={};menu_complete=False
    def finish(status,reason):
        nonlocal reserve
        owner_ok=False
        if reserve:
            m.cap+=final_fee;m.pay('identity',final_fee);reserve=False
            owner_ok=_owner_current(binding,world,intent) and all(world.scope_versions.get(ctx)==pin for ctx,pin in current_pins.items())
            if not owner_ok:
                slot_results.clear();comparisons.clear();status,reason='refused','final_current_owner_or_scope_pin_mismatch'
        c=ContextCost(**m.c);assert c.work_units<=budget
        slots=tuple(slot_results[k] for k in ordered_slots if k in slot_results)
        done={(x.subject,x.constraint) for x in comparisons}
        omitted=tuple(k for k in comparison_keys if k not in done)
        all_pins=owner_ok and menu_complete and len(current_pins)==len(intent.scopes)
        all_slots=owner_ok and menu_complete and len(slots)==len(ordered_slots) and bool(slots) and all(s.qualified for s in slots)
        all_comp=owner_ok and menu_complete and bool(comparison_keys) and not omitted
        if all_slots and all_comp and all_pins:status,reason='comparison_complete','independent_current_scopes_conditional_observations_only'
        return ContextComparisonResult(intent.owner,intent.generation,status,reason,method,
            tuple(ScopePinStatus(s.context,s.scope_version,current_versions.get(s.context),scope_states.get(s.context,'unqualified')) for s in intent.scopes),
            slots,tuple(comparisons),omitted,all_slots,all_comp,owner_ok,all_pins,c)
    try:
        m.pay('identity',4)
        if not _owner_current(binding,world,intent):return finish('refused','stale_or_unbound_owner')
        final_fee=4+len(intent.scopes)
        if final_fee>m.rem:raise _Limit('final_scope_pin_reserve')
        m.cap-=final_fee;reserve=True
        known={};m.pay('menu',len(intent.subjects))
        for subject in intent.subjects:known[subject]=world.entities.get(subject)
        keys_seen=set();requested_by_context={}
        # Explicit menu placeholders for every requested slot, never silently
        # fabricate missing from a scope not requested/current.
        for spec in intent.scopes:
            m.pay('identity')
            current=world.scope_versions.get(spec.context);current_versions[spec.context]=current
            if current is None:state='scope_unobserved'
            elif current!=spec.scope_version:state='stale_scope'
            else:state='current';current_pins[spec.context]=spec.scope_version
            scope_states[spec.context]=state;m.pay('menu',len(spec.constraints));requested_by_context[spec.context]=set(spec.constraints)
            roles={c.role:world.schema.get(c.role) for c in spec.constraints}
            for constraint in spec.constraints:
                role=roles[constraint.role]
                for subject in intent.subjects:
                    m.pay('menu');k=(spec.context,subject,constraint);ordered_slots.append(k)
                    ck=(subject,constraint)
                    if ck not in keys_seen:keys_seen.add(ck);comparison_keys.append(ck)
                    if state!='current':slot_results[k]=_empty(spec,subject,constraint,state,False)
                    elif known[subject] is None:slot_results[k]=_empty(spec,subject,constraint,'unknown_subject',True)
                    elif role is None:slot_results[k]=_empty(spec,subject,constraint,'unknown_role',True)
                    elif known[subject]!=role.domain:slot_results[k]=_empty(spec,subject,constraint,'role_domain_mismatch',True,True)
                    else:slot_results[k]=_empty(spec,subject,constraint,'slot_unqualified',True)
        menu_complete=True
        total_rows=limits.max_total_rows
        for spec in intent.scopes:
            if scope_states[spec.context]!='current':continue
            m.pay('menu',len(intent.subjects)+len(spec.constraints));scope_nodes={s for s in intent.subjects if known[s] is not None}
            scope_rows=limits.max_rows_per_scope
            constraints_by_role={c.role:c for c in spec.constraints}
            batches=[]
            if method in ('scope_union','scope_union_reserved'):
                active=set();active_roles=[]
                # Single explicit applicability pass. No redundant per-role
                # candidate list construction before the combined typed view.
                for constraint in spec.constraints:
                    m.pay('menu',len(intent.subjects));any_applicable=False
                    for subject in intent.subjects:
                        if slot_results[spec.context,subject,constraint].status=='slot_unqualified':
                            active.add(subject);any_applicable=True
                    if any_applicable:active_roles.append(constraint.role)
                if active_roles:
                    m.pay('menu',len(intent.subjects)+len(active_roles))
                    batches=[(tuple(s for s in intent.subjects if s in active),tuple(active_roles))]
            else:
                for constraint in spec.constraints:
                    m.pay('menu',len(intent.subjects));app=tuple(s for s in intent.subjects if slot_results[spec.context,s,constraint].status=='slot_unqualified')
                    if not app:continue
                    if method=='per_slot':
                        m.pay('menu',len(app));batches.extend(((s,),(constraint.role,)) for s in app)
                    else:batches.append((app,(constraint.role,)))
            for subjects,roles in batches:
                if len(scope_nodes)>limits.max_nodes_per_scope:continue
                req=GraphRequest(intent.owner,intent.generation,spec.context,roles,subjects=subjects,expected_scope_version=spec.scope_version)
                def shape(cap):
                    return _shape(cap,subjects,roles,min(total_rows,scope_rows,limits.max_rows_per_slot*len(subjects)*len(roles)),limits.max_nodes_per_scope)
                # Optional conservative union extraction allocation leaves
                # remaining work available for independent closure/projection.
                # Unused allowance flows immediately; never relax output caps.
                ec=m.rem//3 if method=='scope_union_reserved' else m.rem
                view=extract_view(world,req,shape(ec),owner=intent.owner);m.pay('extraction',view.cost.work_units)
                m.pay('projection',1+len(req.roles)+len(req.subjects))
                if not matches_direct_view_request(view,req,spec.scope_version):raise _Invalid('context_requested_view_mismatch')
                vb=shape(m.rem)
                # A known budget-incompatible partial view is not malformed
                # evidence and must not erase already verified other scopes.
                if (len(view.edges)>vb.max_edges or len(view.slots)>vb.max_lookups+1
                    or len(view.seeds)>vb.max_seeds or len(view.roles)>vb.max_roles):continue
                v=verify_current_view(world,view,vb,owner=intent.owner);m.pay('verification',v.work_units)
                if not v.ok:
                    if v.reason.endswith('budget'):continue
                    raise _Invalid('context_current_view:'+v.reason)
                # Independent verified closed slots of a truncated view remain
                # valid individually; absent/truncated slots never mean missing.
                m.pay('projection',len(view.edges)+len(view.slots))
                by_id={e.id:e for e in view.edges};by_slot={}
                for e in view.edges:by_slot.setdefault((e.subject,e.predicate),[]).append(e)
                for slot in view.slots:
                    m.pay('projection')
                    if slot.status=='truncated':continue
                    constraint=constraints_by_role.get(slot.predicate)
                    key=(spec.context,slot.subject,constraint)
                    if constraint is None or key not in slot_results or slot_results[key].status!='slot_unqualified':
                        raise _Invalid('unexpected_context_slot_projection')
                    if len(slot.edge_ids)>min(limits.max_rows_per_slot,scope_rows,total_rows):continue
                    m.pay('projection',len(slot.edge_ids));rows=tuple(by_id[e] for e in slot.edge_ids)
                    m.pay('projection',len(rows));new_nodes={e.object for e in rows}-scope_nodes
                    if len(scope_nodes)+len(new_nodes)>limits.max_nodes_per_scope:continue
                    result=_materialize(spec,slot.subject,constraint,slot,rows,m)
                    _verify_projection(world,spec,slot.subject,constraint,slot,tuple(by_slot.get((slot.subject,slot.predicate),())),result,m)
                    scope_nodes.update(new_nodes);scope_rows-=len(rows);total_rows-=len(rows);slot_results[key]=result
        if not emit_comparisons:return finish('current_slots_only','independently_current_slots_no_pair_output')
        # Exact comparisons only over the same named subject and role/filter
        # key. Different scope menus are explicit not_requested entries.
        pairs_used=entries_used=0
        for subject,constraint in comparison_keys:
            if entries_used+len(intent.scopes)>limits.max_comparison_entries:raise _Limit('comparison_entry_limit')
            m.pay('comparison',len(intent.scopes));entries=[];requested=[]
            for spec in intent.scopes:
                if constraint not in requested_by_context[spec.context]:entries.append(_empty(spec,subject,constraint,'not_requested',scope_states[spec.context]=='current'))
                else:
                    e=slot_results[spec.context,subject,constraint];entries.append(e);requested.append(e)
            entries_used+=len(entries);pair_count=len(requested)*(len(requested)-1)//2
            if pairs_used+pair_count>limits.max_pairs:raise _Limit('comparison_pair_limit')
            pairs=[]
            for j,left in enumerate(requested):
                for right in requested[j+1:]:pairs.append(_pair(left,right,m))
            pairs_used+=len(pairs);groups={}
            for e in requested:
                m.pay('comparison',1+len(e.values))
                if e.qualified and e.status=='observed':groups.setdefault(e.values,[]).append(e.context)
            m.pay('comparison',len(groups)*(1+len(groups).bit_length()))
            observed=tuple(ContextValueGroup(k,tuple(v)) for k,v in sorted(groups.items()))
            allq=all(e.qualified for e in requested);allo=all(e.qualified and e.status=='observed' for e in requested)
            if len(requested)<2:status='single_context_only'
            elif not allq:status='comparison_incomplete'
            elif any(e.status=='conflict' for e in requested):status='conflict_present'
            elif not allo:status='unresolved_observations'
            else:status='observed_values_agree' if len(groups)==1 else 'observed_values_differ'
            result=SlotContextComparison(subject,constraint,tuple(entries),tuple(pairs),observed,status,allq,allo)
            _verify_comparison(intent,slot_results,requested_by_context,scope_states,result,m)
            comparisons.append(result)
        return finish('comparison_partial','one_or_more_scope_slots_unqualified')
    except _Limit as e:return finish('comparison_partial' if slot_results else 'deferred',str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        slot_results.clear();comparisons.clear();return finish('refused',str(e))
