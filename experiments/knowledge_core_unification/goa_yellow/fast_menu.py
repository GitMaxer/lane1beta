"""Opt-in lightweight explicit HKB menu; other intents lazily use full menu.

No inference of intent from graph shape or a learned policy. Only the exact
caller-selected observed_fact_only, hkb_visible, exact empty-law strict_path and
explicit observed-sufficient else conditional branches are handled
without loading the full cognitive graph/operator arsenal.
"""
from .cognitive_types import (ResourceHint, RelationIntent, ObservationIntent,
                              GraphWork, CognitiveResult, Query, FactOnlyQuery,
                              ObservedSufficientTask, OBSERVED_SUFFICIENT_OBJECTIVE)
from .hkb_direct import HKBReadBinding, DirectBudget, direct_hkb_read
from .extraction import StaleSnapshot, NavigationBatch
from .qualified_fact_read import read_qualified_fact

__all__=('dispatch','ResourceHint','RelationIntent','ObservationIntent',
         'GraphWork','CognitiveResult','Query','FactOnlyQuery',
         'ObservedSufficientTask','OBSERVED_SUFFICIENT_OBJECTIVE')

def _dispatch_current_explicit(world,intent,*,budget,cap,navigation,hkb_binding,audit_mode='metered',build_mode='exact'):
    """Same handler used by full menu after its existing pin/resource gate."""
    if type(intent) is ObservedSufficientTask:
        from .observed_sufficient import dispatch_observed_sufficient
        return dispatch_observed_sufficient(world,intent,budget=budget,cap=cap,navigation=navigation,
                                            hkb_binding=hkb_binding,audit_mode=audit_mode,build_mode=build_mode)
    if isinstance(intent,ObservationIntent):
        purpose='observation_only';p=intent.pin;owner,generation,context=p.owner,p.generation,p.context
        if navigation is not None:raise ValueError('observation requires explicit identity')
        if intent.raw_audit and not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        r=read_qualified_fact(world,intent.query,catalog=intent.catalog,pin=intent.pin,
                              total_work_units=cap,binding=hkb_binding,laws=intent.laws,raw_audit=intent.raw_audit)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work_units)
    if isinstance(intent,RelationIntent) and intent.mode=='strict_path' and type(intent.laws) is tuple and not intent.laws:
        owner,generation,context=intent.owner,intent.generation,intent.context
        if navigation is not None:raise ValueError('relation identity must be explicit, not inferred from navigation')
        # Exact GY21 full dispatch strict-path branch. No binding required by
        # this legacy API; no graph arsenal or learned policy imported.
        from .path_read import read_path
        r=read_path(world,owner=owner,context=context,query=intent.query,laws=intent.laws,
                    budget=cap,audit_laws=intent.audit_laws,independent_plan=True)
        status=r.result.status if r.result is not None else ('refused' if any(x in r.stop for x in ('nonexact_HKB_','noncanonical_HKB_','malformed_current_row_type')) else 'unresolved')
        return CognitiveResult('fact',owner,generation,context,budget,cap,status,r.stop,r,
                               relation_work=r.work_units)
    if not isinstance(intent,RelationIntent) or intent.mode!='hkb_visible':
        raise ValueError('explicit visible or observation intent required')
    owner,generation,context=intent.owner,intent.generation,intent.context
    purpose='relation' if intent.laws else 'fact'
    if navigation is not None:raise ValueError('relation identity must be explicit, not inferred from navigation')
    if type(hkb_binding) is not HKBReadBinding or type(intent.laws) is not tuple or any(type(l) is not hkb_binding.law_type or l.head!=intent.query.predicate for l in intent.laws):
        return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_or_mismatched_upstream_binding',cost_scope='visible_hkb_only')
    try:
        r=direct_hkb_read(hkb_binding,world,intent.laws,context,intent.query.subject,
                          DirectBudget(max_visible_units=cap),owner=owner,generation=generation,
                          expected_scope_version=world.scope_versions.get(context,''))
    except (ValueError,TypeError,StaleSnapshot):
        return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','invalid_upstream_binding',cost_scope='visible_hkb_only')
    status='hkb_'+r.answer.status if r.answer is not None else r.status
    return CognitiveResult(purpose,owner,generation,context,budget,cap,status,r.reason,r,
                           relation_work=r.cost.visible_units,cost_scope='visible_hkb_only')

def dispatch(world,intent,*,budget:int,navigation:NavigationBatch|None=None,resources:ResourceHint|None=None,hkb_binding:HKBReadBinding|None=None,
             audit_mode:str='metered',build_mode:str='exact')->CognitiveResult:
    # Non-fast explicit intents use unchanged full dispatch, including all
    # graph/strict-path/recursive semantics, validation and accounting.
    if type(intent) is not ObservedSufficientTask and not isinstance(intent,ObservationIntent) and not (isinstance(intent,RelationIntent) and
            (intent.mode=='hkb_visible' or (intent.mode=='strict_path' and type(intent.laws) is tuple and not intent.laws))):
        from .cognitive_menu import dispatch as full_dispatch
        return full_dispatch(world,intent,budget=budget,navigation=navigation,resources=resources,
                             hkb_binding=hkb_binding,audit_mode=audit_mode,build_mode=build_mode)
    if type(budget) is not int or budget<0:raise ValueError('nonnegative work cap required')
    if audit_mode not in ('metered','legacy_shape') or build_mode not in ('exact','legacy_shape','selected','grouped','view_selected'):
        raise ValueError('invalid audit or build mode')
    if type(intent) is ObservedSufficientTask:
        p=intent.pin;owner,generation,context=p.owner,p.generation,p.context;purpose=OBSERVED_SUFFICIENT_OBJECTIVE
    elif isinstance(intent,ObservationIntent):
        p=intent.pin;owner,generation,context=p.owner,p.generation,p.context;purpose='observation_only'
    else:
        owner,generation,context=intent.owner,intent.generation,intent.context
        purpose='relation' if intent.laws else 'fact'
    if generation!=world.version:
        return CognitiveResult(purpose,owner,generation,context,budget,0,'refused','stale_generation')
    try:
        if resources is not None and type(resources) is not ResourceHint:raise ValueError('invalid resource hint type')
        cap=budget if resources is None else ResourceHint.limit(resources,budget,owner,generation)
        if type(cap) is not int or not 0<=cap<=budget:raise ValueError('invalid effective resource cap')
    except ValueError:
        return CognitiveResult(purpose,owner,generation,context,budget,0,'refused','invalid_resource_hint')
    return _dispatch_current_explicit(world,intent,budget=budget,cap=cap,navigation=navigation,hkb_binding=hkb_binding,
                                      audit_mode=audit_mode,build_mode=build_mode)
