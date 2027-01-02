"""Separate exact typed adviser affordability gate and shared-current option.

Original adviser source unaffected. New gate changes only choice of paid
policy at explicit resource threshold. Shared option separately preserves
current actual independent proofs and legacy standalone-equivalent feature
cost; actual ledger records only shared work. No action execution.
"""
from dataclasses import dataclass,replace,asdict
from hashlib import sha256
try:
    from .typed_voi_advisory import (TypedVOIAdvisory,VisibleFeature,ShadowSuggestion,MAX_ADVISORY_WORK,QUERY_GRANT,MAX_MENU_WORK,FEATURE_GRANT,MAX_OFFERS,POLICY_BYTES,POLICY_SHA,POLICY_HASH_WORK,_Ledger,_Refuse,_Stop,_name,_grammar,_read_current,_demand_check,_question_menu,_rich,check_fixture_menu_authority,suggest_filtered_guarded)
    from .typed_voi_post_bound import (PIN_WORK,ISSUE_WORK,WALK_WORK,SELECTION_WORK,MATERIAL_WORK,ADMISSION_WORK)
    from .hkb_direct import _binding_current
    from .law_catalog import caller_catalog_pin,CatalogBudget,issue_law_catalog,verify_selection_scan
    from .logical_orchestration import LogicalTask,LogicalRead,FlatCertificate,_flat
    from .samecall_logical_reuse import _walk
except ImportError:
    from typed_voi_advisory import (TypedVOIAdvisory,VisibleFeature,ShadowSuggestion,MAX_ADVISORY_WORK,QUERY_GRANT,MAX_MENU_WORK,FEATURE_GRANT,MAX_OFFERS,POLICY_BYTES,POLICY_SHA,POLICY_HASH_WORK,_Ledger,_Refuse,_Stop,_name,_grammar,_read_current,_demand_check,_question_menu,_rich,check_fixture_menu_authority,suggest_filtered_guarded)
    from typed_voi_post_bound import (PIN_WORK,ISSUE_WORK,WALK_WORK,SELECTION_WORK,MATERIAL_WORK,ADMISSION_WORK)
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import _binding_current
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin,CatalogBudget,issue_law_catalog,verify_selection_scan
    from experiments.knowledge_core_unification.goa_yellow.logical_orchestration import LogicalTask,LogicalRead,FlatCertificate,_flat
    from experiments.knowledge_core_unification.goa_yellow.samecall_logical_reuse import _walk
@dataclass(frozen=True)
class AdvisoryGrantDecision:
    remaining_before_choice:int
    common_output:int
    feature_work:int
    static_fee:int
    frozen_fee:int
    static_post_feasible:bool
    frozen_post_feasible:bool
    positive_upper_offer:bool
@dataclass(frozen=True)
class RoutedTypedVOI:
    advice:TypedVOIAdvisory
    requested_mode:str
    used_mode:str|None
    post_grant:int
    post_admissible:bool
    shared_declaration:bool
    grant_decision:AdvisoryGrantDecision|None
    # In shared mode the exact old cheapest feature denotes equivalent
    # standalone cold read work, NOT actual billed shared cost.
    legacy_standalone_equivalent_feature:bool=True
    execution_permitted:bool=False
    hkb_write_permitted:bool=False
    source_authority:bool=False
    production_admitted:bool=False
    @property
    def work(self):return self.advice.work

def _bounded_call(m,category,limit,fn):
    grant=min(limit,m.left)
    if grant<=0:raise _Stop('shared_advisory_grant')
    try:r=fn(grant)
    except (ValueError,TypeError,KeyError,AttributeError) as ex:
        m.pay(category,grant);raise _Stop('shared_advisory_operation:'+str(ex))
    return r,grant

def _prepare_shared(binding,world,p,laws,queries,m):
    """Same-call current catalog authorization only, no supplied receipt."""
    cb=CatalogBudget()
    (fresh,pc),grant=_bounded_call(m,'catalog',PIN_WORK,lambda cap:caller_catalog_pin(binding,world,laws,owner=p.owner,context=p.context,budget=replace(cb,max_work_units=cap)))
    if type(pc) is not int or not 0<=pc<=grant:m.pay('catalog',grant);raise _Refuse('shared_pin_meter_invalid')
    m.pay('catalog',pc)
    if fresh!=p or pc!=PIN_WORK:raise _Refuse('shared_caller_pin_mismatch')
    issue,grant=_bounded_call(m,'catalog',ISSUE_WORK,lambda cap:issue_law_catalog(binding,world,laws,fresh,replace(cb,max_work_units=cap)))
    if type(issue.work_units) is not int or not 0<=issue.work_units<=grant:m.pay('catalog',grant);raise _Refuse('shared_catalog_meter_invalid')
    m.pay('catalog',issue.work_units)
    if issue.catalog is None:raise _Stop('shared_catalog:'+issue.reason)
    if issue.work_units!=ISSUE_WORK:raise _Refuse('shared_catalog_meter_changed')
    t=LogicalTask(fresh,laws,queries[0]);catalog=issue.catalog
    walk,grant=_bounded_call(m,'catalog',WALK_WORK,lambda cap:_walk(catalog,binding,world,t,cap,cb))
    if type(walk.work) is not int or not 0<=walk.work<=grant:m.pay('catalog',grant);raise _Refuse('shared_walk_meter_invalid')
    m.pay('catalog',walk.work)
    if walk.status!='acyclic' or walk.selection is None:raise _Stop('shared_walk:'+walk.reason)
    if walk.work!=WALK_WORK:raise _Refuse('shared_walk_meter_changed')
    selection=walk.selection
    v,grant=_bounded_call(m,'catalog',SELECTION_WORK,lambda cap:verify_selection_scan(binding,world,laws,fresh,selection,expected_predicate='h',budget=replace(cb,max_work_units=cap)))
    if type(v.work_units) is not int or not 0<=v.work_units<=grant:m.pay('catalog',grant);raise _Refuse('shared_selection_meter_invalid')
    m.pay('catalog',v.work_units)
    if not v.ok or v.work_units!=SELECTION_WORK:raise _Refuse('shared_selection:'+v.reason)
    fee=2+sum(3+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None) for d in selection.declarations)+len(selection.dependency_roles)
    if fee!=MATERIAL_WORK:raise _Refuse('shared_materialization_meter_changed')
    m.pay('catalog',fee);selected=selection.materialize(binding)
    if len(selected)!=2 or selection.dependency_depth!=1 or any(l.head!='h' or l.guard is None or l.guard[0]=='h' for l in selected):raise _Refuse('shared_nonflat_declaration')
    return fresh,catalog,selection,selected

def _read_shared(binding,world,p,laws,q,m,prepared):
    fresh,catalog,selection,selected=prepared
    m.pay('logical',4)
    if fresh!=p or catalog._binding is not binding or catalog._world is not world or catalog.pin is not fresh or not _binding_current(binding) or world.version!=fresh.generation or world.scope_versions.get(fresh.context)!=fresh.scope_version or world.entities.get(q.subject)!=world.schema['h'].domain:raise _Refuse('shared_subject_current_pin_changed')
    # Preserve the old cold query grant contract. Actual shared total may
    # permit a subject that would have deferred under duplicated admission.
    cap=min(QUERY_GRANT-MAX_MENU_WORK-PIN_WORK-ADMISSION_WORK,m.left-MAX_MENU_WORK)
    if cap<=0:raise _Stop('shared_query_menu_reserve')
    t=LogicalTask(fresh,laws,q)
    try:status,reason,vals,c,work=_flat(binding,world,t,selection,selected,cap)
    except (ValueError,TypeError,KeyError,AttributeError) as ex:
        m.pay('logical',cap);raise _Stop('shared_flat:'+str(ex))
    if type(work) is not int or not 0<=work<=cap:m.pay('logical',cap);raise _Refuse('shared_flat_meter_invalid')
    m.pay('logical',work)
    if c is None:raise _Stop('current_query_unqualified:'+reason)
    if type(c) is not FlatCertificate or status not in ('unknown','conditional_derived') or not c.independent_set_checked or not c.verification.ok or not c.verification.independently_closed or not c.extraction.complete or c.selection.pin!=fresh or not c.selection.complete or len(c.selection.declarations)!=2 or type(vals) is not tuple or len(vals)>1 or any(type(v) is not tuple or len(v)!=2 or not _name(v[0]) or v[1]!='conditional' for v in vals):raise _Refuse('unseen_current_conditional_proof_shape')
    result=LogicalRead(t.intent,status,reason,'flat',vals,c,True,None,0,work,0,cap)
    return result,PIN_WORK+ADMISSION_WORK+work

def advise_budgeted_fixture_voi(binding,world,*,pin,laws,queries,menu_authority,policy_bytes,budget,post_grant):
    return _advise(binding,world,pin=pin,laws=laws,queries=queries,menu_authority=menu_authority,policy_bytes=policy_bytes,budget=budget,mode='budget_admissible',post_grant=post_grant,shared=False)

def advise_shared_fixture_voi(binding,world,*,pin,laws,queries,menu_authority,policy_bytes,budget,post_grant,mode):
    return _advise(binding,world,pin=pin,laws=laws,queries=queries,menu_authority=menu_authority,policy_bytes=policy_bytes,budget=budget,mode=mode,post_grant=post_grant,shared=True)

def _advise(binding,world,*,pin,laws,queries,menu_authority,policy_bytes,budget,mode,post_grant,shared):
    """Explicit detached advisory, never observation or action execution.

    Exact supported fixture mode and current HKB binding/catalog required.
    Provider-issued availability menu must exactly cover current authorized
    missing-demand keys, otherwise no partial or out-of-distribution advice.
    Budget covers actual adapter work; external issuer work reported
    separately, future provider quote not spent. All result features derived
    in this call, caller cannot supply them.
    """
    if type(budget) is not int or not 0<=budget<=MAX_ADVISORY_WORK:raise ValueError('bounded advisory budget')
    if type(post_grant) is not int or not 1<=post_grant<=MAX_ADVISORY_WORK or type(shared) is not bool:raise ValueError('explicit bounded post grant and adapter')
    requested=mode;used=None;gate=None;m=_Ledger(budget);provider_work=0;labels=(None,None,None,None)
    def finish(status,reason,*,menu=None,features=(),baseline=None,suggested=None,switched=False,qualified=False):
        offer=menu.offers[suggested] if qualified and suggested is not None else None
        original=TypedVOIAdvisory(status,reason,*labels,len(features) if qualified else 0,baseline if qualified else None,suggested if qualified else None,switched if qualified else False,offer,features if qualified else (),m.freeze(),budget,provider_work,qualified,qualified)
        return RoutedTypedVOI(original,requested,used,post_grant,qualified and suggested is not None and m.left>=post_grant,shared,gate if qualified else None,shared)
    try:
        m.pay('admission')
        if type(mode) is not str or mode not in ('filtered_static','filtered_frozen','budget_admissible'):raise _Refuse('explicit_detached_advisory_mode_required')
        if type(policy_bytes) is not bytes or len(policy_bytes)!=POLICY_BYTES:raise _Refuse('exact_frozen_policy_length_required')
        m.pay('policy_validation',POLICY_HASH_WORK)
        if sha256(policy_bytes).hexdigest()!=POLICY_SHA:raise _Refuse('exact_frozen_policy_hash_required')
        _grammar(binding,world,pin,laws,queries,m);labels=(pin.owner,pin.generation,pin.context,pin.scope_version)
        # Exact bounded local producer advertisement; no provider Map read.
        m.pay('admission',6+MAX_OFFERS*4)
        menu=check_fixture_menu_authority(menu_authority,binding,world,owner=pin.owner,generation=pin.generation,context=pin.context,scope_version=pin.scope_version)
        if menu is None:raise _Refuse('current_external_fixture_menu_required')
        provider_work=menu_authority.issue_work
        menus=[];values=[];costs=[];sigs=[]
        prepared=_prepare_shared(binding,world,pin,laws,queries,m) if shared else None
        for q in queries:
            r,cost=_read_shared(binding,world,pin,laws,q,m,prepared) if shared else _read_current(binding,world,pin,laws,q,m)
            sig=_demand_check(binding,world,pin,laws,q,r,m)
            before=m.c['question_menu'];qm=_question_menu(binding,world,pin,r,m)
            fee=m.c['question_menu']-before
            if cost+fee>QUERY_GRANT:raise _Stop('per_query_menu_budget')
            costs.append(cost+fee);menus.append(qm);values.append(tuple(v for v,_ in r.values));sigs.append(sig)
        m.pay('admission',1+sum(len(qm) for qm in menus)+MAX_OFFERS)
        candidates=tuple(sorted({k for qm in menus for k in qm}))
        if len(candidates)>MAX_OFFERS:raise _Refuse('unseen_action_menu_width')
        offered=tuple((x.subject,x.predicate,x.target_type) for x in menu.offers)
        if offered!=candidates:raise _Refuse('provider_menu_not_exact_current_available_demand')
        n=len(candidates)
        cheap_fee=1+sum(len(qm) for qm in menus)+sum(3+len(queries)+n for _ in candidates)
        bound_fee=2+sum(len(sig)+len(laws)+2 for sig in sigs)+sum(6+len(queries) for _ in candidates)
        selection_fee=(6+4*n) if mode=='filtered_frozen' else 1+n
        # Reserve exact fixed fees; rich variable work must also fit 512.
        if cheap_fee+bound_fee+selection_fee>FEATURE_GRANT:raise _Stop('feature_contract_budget')
        m.pay('cheap_features',cheap_fee);m.pay('bound_features',bound_fee)
        m.feature_reserved=selection_fee;m.output_reserved=8+n+6+MAX_OFFERS*4+2*POLICY_HASH_WORK
        if m.left<m.feature_reserved+m.output_reserved:raise _Stop('advisory_feature_reserve')
        rich_start=m.c['rich_features'];out=[]
        for key in candidates:
            qids=[i for i,qm in enumerate(menus) if key in qm and not values[i]]
            allids=[i for i,qm in enumerate(menus) if key in qm]
            sk=key[:2];independent=sum(not values[i] and sk in sig and sig[sk][1]=='missing' for i,sig in enumerate(sigs))
            if independent!=len(qids):raise _Refuse('independent_missing_demand_reach_mismatch')
            miss=min((len(menus[i]) for i in qids),default=100)
            opposite='b' if key[1]=='a' else 'a' if key[1]=='b' else ''
            pair=int(bool(opposite) and any(k[1]==opposite and k!=key for k in candidates))
            g,t,possible,guards=_rich(binding,world,pin,queries,laws,menus,values,key,m)
            upper=min(len(qids),possible) if key[1]=='mode' else len(qids)
            if not 0<=g<=upper<=len(qids)<=3:raise _Refuse('conditional_reach_bound_inconsistent')
            out.append(VisibleFeature(key[1],len(qids),1/miss if miss<100 else 0.0,min((costs[i] for i in allids),default=QUERY_GRANT),pair,int(key[1]=='mode'),g,t,possible,guards,upper))
        feature_work=cheap_fee+bound_fee+(m.c['rich_features']-rich_start)
        static_fee=1+n;frozen_fee=6+4*n
        common_output=8+n+6+MAX_OFFERS*4+2*POLICY_HASH_WORK
        positive_action=any(f.upper>0 for f in out)
        sf=positive_action and feature_work+static_fee<=FEATURE_GRANT and m.left>=static_fee+common_output+post_grant
        ff=positive_action and feature_work+frozen_fee<=FEATURE_GRANT and m.left>=frozen_fee+common_output+post_grant
        if mode=='budget_admissible':
            # Reuse the already charged base1 policy dispatch in both original
            # fee schedules for this constant affordability gate. No added
            # inference fee or new work on the static fallback boundary.
            mode='filtered_frozen' if ff else 'filtered_static'
            selection_fee=frozen_fee if ff else static_fee
        used=mode
        gate=AdvisoryGrantDecision(m.left,common_output,feature_work,static_fee,frozen_fee,sf,ff,positive_action)
        if feature_work+selection_fee>FEATURE_GRANT:raise _Stop('feature_contract_budget')
        m.pay('selection',selection_fee)
        m.pay('policy_validation',2*POLICY_HASH_WORK) # guarded second hash and bounded JSON decode chunks
        advice=suggest_filtered_guarded(tuple(asdict(f) for f in out),policy_bytes,learn=mode=='filtered_frozen')
        if type(advice) is not ShadowSuggestion or type(advice.inference_work) is not int or advice.inference_work!=selection_fee or advice.authoritative_current_view is not False or advice.hkb_write_permitted is not False or advice.execution_permitted is not False or advice.production_admitted is not False or type(advice.status) is not str or advice.status not in ('shadow_abstain','shadow_suggestion') or type(advice.switched) is not bool or not _name(advice.reason):raise _Refuse('shadow_advisory_contract_mismatch')
        positive=tuple(i for i,f in enumerate(out) if f.upper>0)
        expected_base=min(positive,key=lambda i:(-out[i].guaranteed,-out[i].reach,-out[i].completion,i)) if positive else None
        if expected_base is None:
            if advice.baseline_index is not None or advice.suggested_index is not None or advice.switched or advice.status!='shadow_abstain':raise _Refuse('shadow_empty_filter_mismatch')
        else:
            if type(advice.baseline_index) is not int or advice.baseline_index!=expected_base or type(advice.suggested_index) is not int or advice.suggested_index not in positive or advice.switched!=(advice.suggested_index!=advice.baseline_index) or (mode=='filtered_static' and advice.switched):raise _Refuse('shadow_filtered_baseline_mismatch')
            if advice.switched and advice.status!='shadow_suggestion':raise _Refuse('shadow_switch_status_mismatch')
        m.pay('output',8+len(out)+6+MAX_OFFERS*4)
        if not _binding_current(binding) or world.version!=pin.generation or world.scope_versions.get(pin.context)!=pin.scope_version or check_fixture_menu_authority(menu_authority,binding,world,owner=pin.owner,generation=pin.generation,context=pin.context,scope_version=pin.scope_version) is not menu:raise _Refuse('final_current_fixture_pin_changed')
        if advice.suggested_index is not None:
            i=advice.suggested_index
            if type(i) is not int or not 0<=i<n or out[i].upper<=0:raise _Refuse('advisory_not_current_positive_upper_candidate')
        status='qualified_no_action' if advice.suggested_index is None else 'qualified_frozen_advisory' if advice.switched else 'qualified_static_advisory'
        return finish(status,advice.reason,menu=menu,features=tuple(out),baseline=advice.baseline_index,suggested=advice.suggested_index,switched=advice.switched,qualified=True)
    except _Stop as e:return finish('deferred',str(e))
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as e:return finish('refused',str(e))
