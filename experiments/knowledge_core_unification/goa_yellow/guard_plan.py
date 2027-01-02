"""Evidence-gated role pruning, a strong read-only GOA operator control.

This is not learned routing. A verified functional guard can eliminate an
inactive law's body from a bounded extraction request. All original laws are
still sent to final proof evaluation, including stale, unknown, and conflict
cases. Nothing is written to HKB and no physical execution is authorized.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite

from .extraction import (ExtractionBudget, GraphRequest, extract_view,
                         verify_current_view)
from .proofs import (HKBRecurrentResult, MAX_RULES, MAX_WORK, Query, Rule,
                     reason_recurrently_hkb)


@dataclass(frozen=True)
class GuardPlanResult:
    reason: HKBRecurrentResult | None
    status: str
    preflight_status: str
    initial_roles: tuple[str, ...]
    selected_roles: tuple[str, ...]
    excluded_laws: tuple[str, ...]  # observed functional guard differs
    missing_guards: tuple[str, ...]  # open-world unknown; no current path
    guard_conflicts: tuple[str, ...]
    unresolved_guards: tuple[str, ...]
    precheck_work: int
    preflight_extraction_work: int
    preflight_verification_work: int
    preflight_selection_work: int
    main_extraction_work: int
    work: int
    execution_permitted: bool = False


def guarded_reason_hkb(world, query: Query, laws: tuple, *, owner: str,
                       context: str, budget: int,
                       extraction_budget: ExtractionBudget,
                       verification_budget: ExtractionBudget,
                       extraction_fraction: float = .6,
                       guard_fraction: float = .25) -> GuardPlanResult:
    """Use guard observation as a *routing* fact, not as a new learned law.

    Spend one explicit pooled logical budget across optional preflight, final
    extraction and final conditional proof. Extraction/verification keep
    independent row/edge/node caps. Unverified or unresolved guard evidence
    never authorizes role pruning. A closed missing guard is open-world
    unknown, not false; HKB's own finite rule inspection cannot use its path
    until the guard is observed, so omitting the path is safe for this query.
    """
    if type(budget) is not int or not 0 <= budget <= MAX_WORK:
        raise ValueError('invalid pooled cap')
    if not isinstance(extraction_budget,ExtractionBudget) or not isinstance(verification_budget,ExtractionBudget):
        raise ValueError('explicit graph budgets required')
    if type(laws) is not tuple or len(laws)>MAX_RULES:
        raise ValueError('bounded law tuple required')
    if any(type(x) not in (int,float) or not isfinite(x) or not 0 < x < 1
           for x in (extraction_fraction,guard_fraction)):
        raise ValueError('fractions must be finite in (0,1)')
    if not isinstance(query,Query): raise ValueError('query required')
    precheck=pre_extract=pre_verify=pre_select=main_extract=0
    initial_roles=selected_roles=()
    inactive=[];missing=[];conflicts=[];unresolved=[]
    preflight='no_guard'

    def result(r,status):
        return GuardPlanResult(r,status,preflight,initial_roles,selected_roles,
                               tuple(inactive),tuple(missing),tuple(conflicts),tuple(unresolved),
                               precheck,pre_extract,pre_verify,pre_select,main_extract,
                               precheck+pre_extract+pre_verify+pre_select+main_extract+(r.work if r else 0))

    # Typed preflight is required only when pruning is considered; final
    # proof wrapper independently checks all laws/endpoints in every mode.
    try:
        guards=tuple(sorted({l.guard[0] for l in laws if l.guard is not None}))
        initial_roles=tuple(sorted({query.predicate,*guards,
                                    *(p for l in laws for p in l.path)}))
        selected_roles=initial_roles
        if guards:
            if any(l.head!=query.predicate for l in laws):return result(None,'wrong_law_head')
            for law in laws:
                n=2+len(law.path)+(2 if law.guard is not None else 0)
                if precheck+n>budget:return result(None,'precheck_budget')
                precheck+=n
                Rule.from_hkb(world,law,query.subject)
                # A stale fitted law is rejected before any guard can hide it.
                for scope,pin in law.fit_versions:
                    if precheck>=budget:return result(None,'precheck_budget')
                    precheck+=1
                    if world.scope_versions.get(scope)!=pin:
                        return result(None,'refused_stale_law')
    except (AttributeError,KeyError,TypeError,ValueError):
        return result(None,'ill_typed_law')

    if guards and precheck<budget:
        # Bounded deterministic preflight allowance. Guard-only reads cannot
        # exhaust the entire query; if this cap is too small, fall back safely.
        guard_roles=tuple(sorted({query.predicate,*guards}))
        allowance=min(int((budget-precheck)*guard_fraction),16+12*len(guard_roles))
        half=allowance//2
        pre_budget=replace(extraction_budget,max_work_units=min(extraction_budget.max_work_units,half))
        probe=GraphRequest(owner,world.version,context,guard_roles,depth=1,subjects=(query.subject,))
        view=extract_view(world,probe,pre_budget,owner=owner)
        pre_extract=view.cost.work_units
        assert pre_extract<=half
        check_budget=replace(verification_budget,max_work_units=min(verification_budget.max_work_units,allowance-pre_extract))
        verified=verify_current_view(world,view,check_budget,owner=owner)
        pre_verify=verified.work_units
        if not verified.ok:
            preflight='unverified_'+verified.reason
        else:
            # Charge all local guard-index and decision operations. This is
            # an ephemeral index over the bounded preflight view, not HKB.
            selection_cap=allowance-pre_extract-pre_verify
            needed=len(view.edges)+len(view.slots)
            if needed>selection_cap:
                preflight='selection_budget'
            else:
                pre_select=needed
                slots={(s.subject,s.predicate):s for s in view.slots}
                edges={e.id:e for e in view.edges}
                selected={query.predicate,*guards}
                admitted=[]
                preflight='verified'
                for law in laws:
                    if law.guard is None:
                        selected.update(law.path);continue
                    predicate,value=law.guard
                    slot=slots.get((query.subject,predicate))
                    cost=1+(len(slot.edge_ids) if slot is not None else 0)
                    if pre_select+cost>selection_cap:
                        preflight='selection_partial'
                        selected.update(law.path);unresolved.append(law.key)
                        continue
                    pre_select+=cost
                    if slot is None or slot.status=='truncated':
                        selected.update(law.path);unresolved.append(law.key)
                    elif slot.status=='conflict':
                        # Keep the guard and final law; no path traversal is
                        # needed for a known functional conflict.
                        conflicts.append(law.key)
                    elif slot.status=='missing':
                        missing.append(law.key)
                    elif slot.status=='observed' and slot.functional:
                        if any(edges[eid].object==value for eid in slot.edge_ids):
                            selected.update(law.path);admitted.append(law.key)
                        else: inactive.append(law.key)
                    else:
                        selected.update(law.path);unresolved.append(law.key)
                selected_roles=tuple(sorted(selected))
    spent=precheck+pre_extract+pre_verify+pre_select
    if spent>budget:raise AssertionError('preflight exceeded pooled cap')
    if spent==budget:return result(None,'work_cap')
    depth=max((len(l.path) for l in laws),default=1)
    cap=int((budget-spent)*extraction_fraction)
    request=GraphRequest(owner,world.version,context,selected_roles,depth=depth,subjects=(query.subject,))
    e=replace(extraction_budget,max_work_units=min(extraction_budget.max_work_units,cap))
    view=extract_view(world,request,e,owner=owner)
    main_extract=view.cost.work_units
    remaining=budget-spent-main_extract
    final=reason_recurrently_hkb(world,view,query,laws,owner=owner,
                                  verification_budget=verification_budget,
                                  extension_budget=extraction_budget,budget=remaining,
                                  max_rounds=1,force_rules=bool(laws))
    out=result(final,final.stop)
    if out.work>budget:raise AssertionError('guard route exceeded pooled cap')
    return out
