"""Lossless current context-slot relation groups and explicit pair expansion.

Different output shape from full pair materialization: complete per-context
receipts once, exact semantic/status/source classes, independently verified
membership. Pair output only on explicit request and fully charged.
No cross-context truth, chronology, identity inference or HKB write.
"""
from dataclasses import dataclass
from .context_comparison import (
    ContextComparisonIntent,ContextComparisonBudget,ScopeRoleConstraint,ContextSlotResult,
    ContextPairComparison,ContextValueGroup,_read_context_slots,_owner_current,_Meter as _ContextMeter,
    _pair as _raw_pair,_Limit)
from .extraction import _name
from .law_catalog import MAX_WORK

class _Invalid(Exception):pass
class _Meter:
    def __init__(self,cap):self.cap=cap;self.work=0
    def pay(self,n=1):
        if self.work+n>self.cap:raise _Limit('compact_context_work_limit')
        self.work+=n
    @property
    def rem(self):return self.cap-self.work

class _PairAdapter:
    def __init__(self,m):self.m=m
    def pay(self,key,n=1):self.m.pay(n)

@dataclass(frozen=True)
class ContextSemanticClass:
    status:str
    qualified:bool
    scope_current:bool
    values:tuple[str,...]
    selected_source_groups:tuple[str,...]
    current_source_groups:tuple[str,...]
    contexts:tuple[str,...]

@dataclass(frozen=True)
class CompactSlotComparison:
    subject:str
    constraint:ScopeRoleConstraint
    requested_contexts:tuple[str,...]
    not_requested_contexts:tuple[str,...]
    classes:tuple[ContextSemanticClass,...]
    observed_value_groups:tuple[ContextValueGroup,...]
    status:str
    all_requested_slots_qualified:bool
    all_requested_observed:bool

@dataclass(frozen=True)
class ContextPairRequest:
    subject:str
    constraint:ScopeRoleConstraint
    left_context:str
    right_context:str
    def __post_init__(self):
        if (not _name(self.subject) or len(self.subject)>1024 or type(self.constraint)is not ScopeRoleConstraint
            or not _name(self.left_context) or not _name(self.right_context) or self.left_context==self.right_context
            or max(len(self.left_context),len(self.right_context))>1024):
            raise ValueError('explicit same named subject/filter and distinct current contexts required')

@dataclass(frozen=True)
class ExpandedPairBlock:
    subject:str
    constraint:ScopeRoleConstraint
    pairs:tuple[ContextPairComparison,...]

@dataclass(frozen=True)
class CompactContextResult:
    owner:str
    generation:str
    status:str
    reason:str
    method:str
    output_mode:str
    scope_statuses:tuple
    slots:tuple[ContextSlotResult,...]
    groups:tuple[CompactSlotComparison,...]
    expanded_blocks:tuple[ExpandedPairBlock,...]
    potential_pair_count:int
    expanded_pair_count:int
    groups_independently_verified:bool
    expansion_complete:bool
    complete_all_slots:bool
    final_owner_pin_verified:bool
    all_requested_scope_pins_current:bool
    work_units:int
    slot_work:int
    group_work:int
    partition_verification_work:int
    expansion_work:int
    identity_inferred:bool=False
    cross_scope_truth:bool=False
    temporal_order_inferred:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

def _sig(x):
    return (x.status,x.qualified,x.scope_current,x.values,x.selected_source_groups,x.current_source_groups)

def _sig_fee(x):return 1+len(x.values)+len(x.selected_source_groups)+len(x.current_source_groups)

def _inventory(intent,slots,m):
    """Exact declared current slot inventory, no hidden context/role lookup."""
    expected=[];keys=[];seen=set();menus={};contexts_for={}
    for spec in intent.scopes:
        m.pay(len(spec.constraints));menus[spec.context]=set(spec.constraints)
        for constraint in spec.constraints:
            contexts_for.setdefault(constraint,[]).append(spec.context)
            for subject in intent.subjects:
                m.pay();expected.append((spec.context,subject,constraint))
                k=(subject,constraint)
                if k not in seen:seen.add(k);keys.append(k)
    if len(slots)!=len(expected):raise _Limit('incomplete_declared_current_slot_inventory')
    m.pay(len(slots));by={}
    for slot in slots:
        k=(slot.context,slot.subject,slot.constraint)
        if k in by:raise _Invalid('duplicate_current_receipt_slot')
        by[k]=slot
    m.pay(len(expected))
    if set(by)!=set(expected):raise _Invalid('omitted_or_unauthorized_current_receipt_slot')
    return tuple(keys),menus,by,{k:tuple(v) for k,v in contexts_for.items()}

def _status(slots,groups):
    allq=all(s.qualified for s in slots);allo=all(s.qualified and s.status=='observed' for s in slots)
    if len(slots)<2:status='single_context_only'
    elif not allq:status='comparison_incomplete'
    elif any(s.status=='conflict' for s in slots):status='conflict_present'
    elif not allo:status='unresolved_observations'
    else:status='observed_values_agree' if len(groups)==1 else 'observed_values_differ'
    return status,allq,allo

def _encode(intent,keys,menus,by,limits,m):
    groups=[];potential=entries=0
    for subject,constraint in keys:
        entries+=len(intent.scopes)
        if entries>limits.max_comparison_entries:raise _Limit('compact_context_entry_limit')
        m.pay(len(intent.scopes));classes={};observed={};requested=[];absent=[];slots=[]
        for spec in intent.scopes:
            if constraint not in menus[spec.context]:absent.append(spec.context);continue
            requested.append(spec.context);s=by[spec.context,subject,constraint];slots.append(s)
            m.pay(_sig_fee(s));classes.setdefault(_sig(s),[]).append(spec.context)
            if s.qualified and s.status=='observed':observed.setdefault(s.values,[]).append(spec.context)
        m.pay(len(classes)+len(observed)*(1+len(observed).bit_length())+len(slots))
        cs=tuple(ContextSemanticClass(*sig,tuple(members)) for sig,members in classes.items())
        vs=tuple(ContextValueGroup(v,tuple(ctxs)) for v,ctxs in sorted(observed.items()))
        status,allq,allo=_status(slots,observed)
        m.pay();potential+=len(requested)*(len(requested)-1)//2
        groups.append(CompactSlotComparison(subject,constraint,tuple(requested),tuple(absent),cs,vs,status,allq,allo))
    return tuple(groups),potential

def _verify_groups(intent,scope_statuses,keys,menus,by,groups,potential,m):
    """Independent complete exact membership/status/provenance signature check.
    Reconstruct expected menu partition from actual current verified receipts;
    no producer hash, no pair enumeration, no negative or temporal inference.
    """
    m.pay(len(groups)+len(scope_statuses));scope_state={s.context:s for s in scope_statuses}
    # Reconstruct the entire declared key/slot inventory directly from the
    # caller's authorized menus, independently of encoder keys/index.
    expected_slots=set();expected_keys=[];seen=set();actual_menus={}
    for spec in intent.scopes:
        m.pay(len(spec.constraints));actual_menus[spec.context]=frozenset(spec.constraints)
        for constraint in spec.constraints:
            for subject in intent.subjects:
                m.pay();expected_slots.add((spec.context,subject,constraint));key=(subject,constraint)
                if key not in seen:seen.add(key);expected_keys.append(key)
    m.pay(len(by)+len(expected_keys))
    if set(by)!=expected_slots or tuple(keys)!=tuple(expected_keys) or tuple((g.subject,g.constraint) for g in groups)!=tuple(expected_keys):
        raise _Invalid('compact_group_or_slot_key_omission')
    total_pairs=0;scope_index={s.context:j for j,s in enumerate(intent.scopes)};m.pay(len(scope_index))
    for group in groups:
        subject,constraint=group.subject,group.constraint;m.pay(len(intent.scopes))
        requested=tuple(s.context for s in intent.scopes if constraint in actual_menus[s.context])
        absent=tuple(s.context for s in intent.scopes if constraint not in actual_menus[s.context])
        if (group.requested_contexts,group.not_requested_contexts)!=(requested,absent):raise _Invalid('compact_requested_context_mismatch')
        m.pay(len(requested));requested_set=set(requested)
        actual={};seen_signatures=set();first=-1
        for cls in group.classes:
            m.pay(_sig_fee(cls)+len(cls.contexts))
            signature=_sig(cls)
            if signature in seen_signatures or not cls.contexts:raise _Invalid('compact_duplicate_or_empty_class')
            seen_signatures.add(signature)
            previous=-1
            for context in cls.contexts:
                if context not in scope_index or context in actual or context not in requested_set:
                    raise _Invalid('compact_duplicate_or_unauthorized_member')
                current_index=scope_index[context]
                if current_index<=previous:raise _Invalid('compact_class_context_order')
                previous=current_index;actual[context]=signature
            if scope_index[cls.contexts[0]]<=first:raise _Invalid('compact_class_order')
            first=scope_index[cls.contexts[0]]
        m.pay(len(requested))
        if set(actual)!=requested_set:raise _Invalid('compact_context_member_omission')
        observed={};qual=True;all_observed=True;conflict=False
        for context in requested:
            s=by[context,subject,constraint];m.pay(_sig_fee(s)+len(s.current_edges))
            state=scope_state[context]
            if ((s.context,s.scope_version,s.subject,s.constraint)!=(context,state.requested_scope_version,subject,constraint)
                or s.scope_current!=(state.status=='current') or s.qualified and not s.scope_current
                or s.status!='observed' and (s.values or s.selected_source_groups)):
                raise _Invalid('compact_current_receipt_metadata_mismatch')
            if any((e.context,e.scope_version,e.subject,e.predicate,e.version,e.status,e.polarity)!=(context,s.scope_version,subject,constraint.role,intent.generation,'observation',1) for e in s.current_edges):
                raise _Invalid('compact_cross_scope_receipt')
            if actual[context]!=_sig(s):raise _Invalid('compact_status_value_source_signature_mismatch')
            qual=qual and s.qualified;all_observed=all_observed and s.qualified and s.status=='observed';conflict=conflict or s.status=='conflict'
            if s.qualified and s.status=='observed':observed.setdefault(s.values,[]).append(context)
        m.pay(len(observed)*(1+len(observed).bit_length()))
        expected_groups=tuple(ContextValueGroup(k,tuple(v)) for k,v in sorted(observed.items()))
        if len(requested)<2:status='single_context_only'
        elif not qual:status='comparison_incomplete'
        elif conflict:status='conflict_present'
        elif not all_observed:status='unresolved_observations'
        elif len(observed)==1:status='observed_values_agree'
        else:status='observed_values_differ'
        if (group.observed_value_groups,group.status,group.all_requested_slots_qualified,group.all_requested_observed)!=(expected_groups,status,qual,all_observed):
            raise _Invalid('compact_observed_group_or_aggregate_mismatch')
        m.pay();total_pairs+=len(requested)*(len(requested)-1)//2
    if total_pairs!=potential:raise _Invalid('compact_potential_pair_count_mismatch')

def _pair_from_class(left,right,left_context,right_context,m):
    m.pay(1+len(left.values)+len(right.values)+len(left.selected_source_groups)+len(right.selected_source_groups))
    if not (left.qualified and right.qualified):return ContextPairComparison(left_context,right_context,'comparison_incomplete')
    if left.status=='conflict' or right.status=='conflict':return ContextPairComparison(left_context,right_context,'conflict_present')
    if left.status!='observed' or right.status!='observed':return ContextPairComparison(left_context,right_context,'unresolved_observations')
    x=set(left.values);y=set(right.values);same=x==y;source_same=set(left.selected_source_groups)==set(right.selected_source_groups)
    m.pay((len(x)+len(y))*(1+(len(x)+len(y)).bit_length()))
    return ContextPairComparison(left_context,right_context,'observed_values_agree' if same else 'observed_values_differ',
                tuple(sorted(x&y)),tuple(sorted(x-y)),tuple(sorted(y-x)),source_same,same and not source_same)

def _expand(keys,contexts_for,by,groups,requests,expand_all,limits,m):
    # Explicit all-pair expansion costs proportional to actual pair output;
    # caller-selected request mode does not enumerate unrequested pairs.
    if expand_all:
        count=0
        for key in keys:
            m.pay();members=contexts_for[key[1]];count+=len(members)*(len(members)-1)//2
        if count>limits.max_pairs:raise _Limit('explicit_pair_expansion_limit')
        m.pay(count)
        requests=tuple(ContextPairRequest(key[0],key[1],a,b) for key in keys for j,a in enumerate(contexts_for[key[1]]) for b in contexts_for[key[1]][j+1:])
    if len(requests)>limits.max_pairs:raise _Limit('explicit_pair_expansion_limit')
    lookup={}
    if groups:
        m.pay(len(requests)+len(groups));needed={(r.subject,r.constraint) for r in requests}
        for group in groups:
            key=(group.subject,group.constraint)
            if key not in needed:continue
            for cls in group.classes:
                m.pay(len(cls.contexts))
                for context in cls.contexts:lookup[key+(context,)]=cls
    blocks={}
    for req in requests:
        m.pay();key=(req.subject,req.constraint)
        left=by[req.left_context,req.subject,req.constraint];right=by[req.right_context,req.subject,req.constraint]
        a=lookup[key+(req.left_context,)] if groups else left
        b=lookup[key+(req.right_context,)] if groups else right
        pair=_pair_from_class(a,b,req.left_context,req.right_context,m)
        expected=_raw_pair(left,right,_PairAdapter(m))
        if pair!=expected:raise _Invalid('compact_pair_reconstruction_mismatch')
        blocks.setdefault(key,[]).append(pair)
    m.pay(len(blocks)+len(requests))
    return tuple(ExpandedPairBlock(k[0],k[1],tuple(v)) for k,v in blocks.items()),len(requests)

def _verify_expansion_coverage(intent,blocks,requests,expand_all,m):
    """Independent requested-pair output coverage and no duplicate relations."""
    expected={}
    if expand_all:
        # Derive all requested context membership from the actual caller menu,
        # not encoder groups or expansion index.
        for spec in intent.scopes:
            for c in spec.constraints:
                for subject in intent.subjects:
                    m.pay();expected.setdefault((subject,c),[]).append(spec.context)
        expected_pairs={}
        for key,contexts in expected.items():
            n=len(contexts);m.pay(n*(n-1)//2)
            if n>1:expected_pairs[key]=tuple((a,b) for j,a in enumerate(contexts) for b in contexts[j+1:])
    else:
        expected_pairs={}
        for r in requests:
            m.pay();expected_pairs.setdefault((r.subject,r.constraint),[]).append((r.left_context,r.right_context))
        expected_pairs={k:tuple(v) for k,v in expected_pairs.items()}
    m.pay(len(blocks)+len(expected_pairs));seen=set();count=0
    for block in blocks:
        key=(block.subject,block.constraint)
        if key in seen or key not in expected_pairs:raise _Invalid('compact_expanded_key_omission_or_duplicate')
        seen.add(key);m.pay(len(block.pairs));actual=tuple((p.left_context,p.right_context) for p in block.pairs)
        if actual!=expected_pairs[key]:raise _Invalid('compact_expanded_pair_coverage_mismatch')
        count+=len(actual)
    if seen!=set(expected_pairs):raise _Invalid('compact_expanded_key_coverage_mismatch')
    return count

def _read(binding,world,intent,*,budget,method,limits,include_groups,pair_requests,expand_all):
    if type(intent)is not ContextComparisonIntent or type(limits)is not ContextComparisonBudget or type(budget)is not int or not 0<=budget<=MAX_WORK:
        raise ValueError('explicit bounded current comparison required')
    if type(expand_all)is not bool or expand_all and pair_requests is not None:
        raise ValueError('explicit pair requests or all-pair expansion, not both')
    if pair_requests is not None and (type(pair_requests)is not tuple or len(pair_requests)>limits.max_pairs
         or any(type(r)is not ContextPairRequest for r in pair_requests) or len(set(pair_requests))!=len(pair_requests)):
        raise ValueError('distinct bounded pair requests required')
    # Authorization checked prior to data work. A pair cannot silently add
    # a context/role/filter not included in the caller's exact current menu.
    menus={s.context:set(s.constraints) for s in intent.scopes}
    if pair_requests and any(r.subject not in intent.subjects or r.constraint not in menus.get(r.left_context,()) or r.constraint not in menus.get(r.right_context,()) for r in pair_requests):
        raise ValueError('pair request not explicitly authorized in both context menus')
    m=_Meter(budget);base=None;groups=();blocks=();potential=expanded=gw=vw=ew=0;verified=expanded_ok=False;reserved=False
    mode='groups_only' if pair_requests is None and not expand_all else 'groups_and_all_pairs' if include_groups and expand_all else 'direct_all_pairs' if expand_all else 'groups_and_requested_pairs' if include_groups else 'direct_requested_pairs'
    def finish(status,reason):
        nonlocal reserved,verified,expanded_ok,groups,blocks
        owner_ok=False
        if reserved:
            m.cap+=final_fee;m.pay(final_fee);reserved=False
            owner_ok=bool(base and base.final_owner_pin_verified and _owner_current(binding,world,intent)
                         and all(world.scope_versions.get(s.context)==s.current_scope_version for s in base.scope_statuses if s.status!='unqualified'))
            if base and base.final_owner_pin_verified and not owner_ok:
                status,reason='refused','compact_final_current_pin_mismatch';verified=expanded_ok=False;groups=();blocks=()
        assert m.work<=budget
        return CompactContextResult(intent.owner,intent.generation,status,reason,method,mode,
            base.scope_statuses if base else (),base.slots if base and owner_ok else (),groups if verified and owner_ok else (),
            blocks if expanded_ok and owner_ok else (),potential,expanded if expanded_ok and owner_ok else 0,verified and owner_ok,
            expanded_ok and owner_ok,bool(base and base.complete_all_slots and owner_ok),owner_ok,
            bool(base and base.all_requested_scope_pins_current and owner_ok),m.work,base.work_units if base else 0,gw,vw,ew)
    try:
        # Meter all explicit authorization/preflight checks before actual
        # slot reading. Base independently qualifies current scope slots.
        m.pay(2+len(intent.scopes)+sum(len(s.constraints) for s in intent.scopes)+len(intent.subjects)+len(pair_requests or ()))
        final_fee=4+len(intent.scopes)
        if final_fee>m.rem:raise _Limit('compact_final_pin_reserve')
        m.cap-=final_fee;reserved=True
        base=_read_context_slots(binding,world,intent,budget=m.rem,method=method,limits=limits);m.pay(base.work_units)
        if not base.final_owner_pin_verified:return finish('unqualified','current_slot_owner_pin_required')
        start=m.work
        try:
            keys,menus,by,contexts_for=_inventory(intent,base.slots,m)
            if include_groups:groups,potential=_encode(intent,keys,menus,by,limits,m)
            else:
                for key in keys:
                    m.pay();n=len(contexts_for[key[1]]);potential+=n*(n-1)//2
        finally:gw=m.work-start
        start=m.work
        try:
            if include_groups:
                _verify_groups(intent,base.scope_statuses,keys,menus,by,groups,potential,m);verified=True
        finally:vw=m.work-start
        if pair_requests is not None or expand_all:
            start=m.work
            try:
                blocks,expanded=_expand(keys,contexts_for,by,groups if include_groups else (),pair_requests or (),expand_all,limits,m)
                independently_counted=_verify_expansion_coverage(intent,blocks,pair_requests or (),expand_all,m)
                if independently_counted!=expanded or expand_all and expanded!=potential:raise _Invalid('compact_expansion_count_mismatch')
                expanded_ok=True
            finally:ew=m.work-start
        return finish('compact_complete' if include_groups else 'requested_pairs_complete',
                      'exact_current_receipts_conditional_relation_only')
    except _Limit as e:
        return finish('compact_groups_complete_expansion_deferred' if verified else 'deferred',str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        verified=expanded_ok=False;groups=();blocks=()
        return finish('refused',str(e))

def read_context_comparison_groups(binding,world,intent,*,budget,method='scope_union',limits=ContextComparisonBudget(),pair_requests=None,expand_all=False):
    """Explicit compressed relation, optional fully charged exact pair expansion."""
    return _read(binding,world,intent,budget=budget,method=method,limits=limits,include_groups=True,pair_requests=pair_requests,expand_all=expand_all)

def read_context_requested_pairs(binding,world,intent,*,budget,method='scope_union',limits=ContextComparisonBudget(),pair_requests=None,expand_all=False):
    """Strong direct exact comparison control with same current receipt output.
    No compressed groups built. Only explicitly requested pairs materialized.
    """
    if pair_requests is None and not expand_all:raise ValueError('explicit pair output required')
    return _read(binding,world,intent,budget=budget,method=method,limits=limits,include_groups=False,pair_requests=pair_requests,expand_all=expand_all)
