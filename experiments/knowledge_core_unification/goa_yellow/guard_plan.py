"""Evidence-gated role pruning, a strong read-only GOA operator control.

This is not learned routing. A verified functional guard can eliminate an
inactive law's body from a bounded extraction request. All original laws are
still sent to final proof evaluation, including stale, unknown, and conflict
cases. Nothing is written to HKB and no physical execution is authorized.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite

from .extraction import (ExtractionBudget, GraphRequest, extend_view, extract_view,
                         verify_current_view)
from .proofs import (HKBRecurrentResult, MAX_RULES, MAX_WORK, Query, Rule,
                     reason_recurrently_hkb)


@dataclass(frozen=True)
class GuardPlanResult:
    reason: HKBRecurrentResult | None
    status: str
    preflight_status: str
    retry_status: str
    cache_guard_value: bool
    retry_fraction: float
    initial_roles: tuple[str, ...]
    selected_roles: tuple[str, ...]
    excluded_laws: tuple[str, ...]  # observed functional guard differs
    missing_guards: tuple[str, ...]  # open-world unknown; no current path
    guard_conflicts: tuple[str, ...]
    unresolved_guards: tuple[str, ...]
    precheck_work: int
    preflight_extraction_work: int
    preflight_verification_work: int
    preflight_retry_work: int
    preflight_selection_work: int
    main_extraction_work: int
    work: int
    execution_permitted: bool = False


def guarded_reason_hkb(world, query: Query, laws: tuple, *, owner: str,
                       context: str, budget: int,
                       extraction_budget: ExtractionBudget,
                       verification_budget: ExtractionBudget,
                       extraction_fraction: float = .6,
                       guard_fraction: float = .25,
                       retry_fraction: float = 0.,
                       cache_guard_value: bool | None = None) -> GuardPlanResult:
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
    if type(retry_fraction) not in (int,float) or not isfinite(retry_fraction) or not 0 <= retry_fraction < 1:
        raise ValueError('retry fraction must be finite in [0,1)')
    if cache_guard_value is None:cache_guard_value=bool(retry_fraction)
    if type(cache_guard_value) is not bool:raise ValueError('cache_guard_value must be bool')
    if not isinstance(query,Query): raise ValueError('query required')
    precheck=pre_extract=pre_verify=pre_retry=pre_select=main_extract=0
    initial_roles=selected_roles=()
    inactive=[];missing=[];conflicts=[];unresolved=[]
    preflight='no_guard'
    retry_status='not_requested'

    def result(r,status):
        return GuardPlanResult(r,status,preflight,retry_status,cache_guard_value,float(retry_fraction),initial_roles,selected_roles,
                               tuple(inactive),tuple(missing),tuple(conflicts),tuple(unresolved),
                               precheck,pre_extract,pre_verify,pre_retry,pre_select,main_extract,
                               precheck+pre_extract+pre_verify+pre_retry+pre_select+main_extract+(r.work if r else 0))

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
        retry_allowance=0
        # Optional candidate. Only an actually skipped atomic posting can
        # trigger a retry; row count is a cost hint, never evidence of value.
        # Extend only unresolved guard slots, never the whole graph. Prior
        # verification and newly read rows share a pooled cap, and the new
        # view must pass current verification before pruning. On failure keep
        # the previous verified view (if any), not a partial guard answer.
        if retry_fraction and view.cost.rows_skipped_before_inspection:
            target_scan=len(view.slots)*len(guards)
            remaining=budget-precheck-pre_extract-pre_verify
            retry_allowance=min(int(remaining*retry_fraction),
                                16+4*view.cost.rows_skipped_before_inspection+
                                6*len(guards)+2*len(view.slots)+target_scan)
            targets=()
            if retry_allowance>=target_scan:
                pre_retry=target_scan
                targets=tuple((query.subject,g) for g in guards
                              if not any(s.subject==query.subject and s.predicate==g and
                                         s.status!='truncated' for s in view.slots))
            else:retry_status='retry_budget'
            if targets and retry_allowance>target_scan+1:
                x=extend_view(world,view,targets,extraction_budget,owner=owner,
                              verification_budget=verification_budget,
                              max_total_work_units=(retry_allowance-target_scan)//2)
                pre_retry+=x.work_units
                retry_status='extension_'+x.status
                if x.view.view_digest!=view.view_digest:
                    vb=replace(verification_budget,max_work_units=min(
                        verification_budget.max_work_units,retry_allowance-pre_retry))
                    newcheck=verify_current_view(world,x.view,vb,owner=owner)
                    pre_retry+=newcheck.work_units
                    if newcheck.ok:
                        view=x.view;verified=newcheck;retry_status='extended_verified'
                    else:retry_status='new_view_'+newcheck.reason
            elif targets:retry_status='retry_budget'
        if not verified.ok:
            preflight='unverified_'+verified.reason
        else:
            # Charge all local guard-index and decision operations. This is
            # an ephemeral index over the bounded preflight view, not HKB.
            selection_cap=allowance+retry_allowance-pre_extract-pre_verify-pre_retry
            needed=len(view.edges)+len(view.slots)
            if cache_guard_value:
                # Verified functional observed slots already guarantee one
                # value across all supporting receipts. Read the value once
                # per unique guard predicate; do not rescan corroboration for
                # every law. Reserve at most the actual bounded index/law
                # decisions from the remaining total if small preflight caps
                # would otherwise discard this verified routing evidence.
                decision_upper=needed+len(laws)+len(guards)
                remaining=budget-precheck-pre_extract-pre_verify-pre_retry
                selection_cap=min(remaining,max(selection_cap,decision_upper))
            if needed>selection_cap:
                preflight='selection_budget'
            else:
                pre_select=needed
                slots={(s.subject,s.predicate):s for s in view.slots}
                edges={e.id:e for e in view.edges}
                selected={query.predicate,*guards}
                admitted=[]
                guard_values={}
                preflight='verified'
                for law in laws:
                    if law.guard is None:
                        selected.update(law.path);continue
                    predicate,value=law.guard
                    slot=slots.get((query.subject,predicate))
                    if cache_guard_value:
                        cost=1+int(slot is not None and slot.status=='observed' and
                                   slot.functional and predicate not in guard_values)
                    else:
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
                        if cache_guard_value:
                            if predicate not in guard_values:
                                guard_values[predicate]=edges[slot.edge_ids[0]].object
                            active=guard_values[predicate]==value
                        else:
                            active=any(edges[eid].object==value for eid in slot.edge_ids)
                        if active:
                            selected.update(law.path);admitted.append(law.key)
                        else: inactive.append(law.key)
                    else:
                        selected.update(law.path);unresolved.append(law.key)
                selected_roles=tuple(sorted(selected))
    spent=precheck+pre_extract+pre_verify+pre_retry+pre_select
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
