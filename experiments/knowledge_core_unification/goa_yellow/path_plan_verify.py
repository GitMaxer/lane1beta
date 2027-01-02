"""Independent completeness verification for a declared HKB path-plan receipt.

This deliberately does not replay the extractor's shared trie. It validates
current local slots against the actual Map, then traverses each authorized
ordered path independently over those slots. No HKB global scan or writes.
"""
from dataclasses import dataclass, replace

from .extraction import (ExtractionBudget, Verification, GraphView, verify_current_view,
                         SeedHit, _name, _local_component_types, _require_role,
                         NoncanonicalHKBComponent)
from .path_extraction import PathPlan, PlannedExtraction, PathSpec, PlanLimits, PlanCost


@dataclass(frozen=True)
class PathPlanVerification:
    ok: bool
    reason: str
    claimed_complete: bool
    independently_closed: bool
    current_view: Verification
    plan_work: int = 0
    required_slots: tuple[tuple[str, str], ...] = ()
    unresolved_slots: tuple[tuple[str, str], ...] = ()
    conflict_slots: tuple[tuple[str, str], ...] = ()
    active_paths: tuple[str, ...] = ()
    inactive_paths: tuple[str, ...] = ()
    execution_permitted: bool = False
    # In the original plan receipt inactive_paths meant operationally not
    # activated. These separate epistemic reasons prevent reading a closed
    # missing guard as an observed negative guard.
    missing_guard_paths: tuple[str, ...] = ()
    conflicting_guard_paths: tuple[str, ...] = ()
    observed_inactive_paths: tuple[str, ...] = ()

    @property
    def work_units(self):
        return self.current_view.work_units + self.plan_work


class _Exhausted(Exception):
    pass


class _Meter:
    def __init__(self, cap):
        self.cap, self.used = cap, 0

    def charge(self, n=1):
        if self.used+n > self.cap:
            raise _Exhausted
        self.used += n


def verify_path_plan(world, plan: PathPlan, result: PlannedExtraction,
                     budget: ExtractionBudget, *, owner: str,
                     expected_plan_digest: str,
                     expected_receipt: str | None = None,
                     expected_laws: tuple | None = None,
                     limits: PlanLimits = PlanLimits()) -> PathPlanVerification:
    """Bind completeness to the trusted declaration and exact current slots.

    Caller must supply the declaration digest captured from the authorized
    request, not simply echo an untrusted result's plan_digest. If supplied,
    expected_laws are the original current HKB Laws; their paths, guards and
    version pins must match exactly. An optional externally retained receipt
    digest detects any later mutation of the delivered receipt, but neither a
    digest nor this verifier authenticates an engine's reported historical CPU
    work. Costs here are newly measured independent logical work.

    The same pooled verification cap is shared by current-slot verification
    and independent per-path traversal. An incomplete extraction can be
    verified sound without claiming closure; a claimed complete extraction
    must contain every required closed slot and no unrelated extras.
    """
    initial = Verification(False, "not_run")
    if (not isinstance(plan, PathPlan) or not isinstance(result, PlannedExtraction) or
            not isinstance(budget, ExtractionBudget) or not isinstance(limits, PlanLimits) or
            not _name(owner) or type(expected_plan_digest) is not str):
        return PathPlanVerification(False,"invalid_input",False,False,initial)
    claimed = result.complete
    current = initial
    meter = _Meter(budget.max_work_units)
    required, unresolved, conflicts = set(), set(), set()
    active, inactive = [], []
    missing_guards, conflicting_guards, observed_inactive = [], [], []

    def finish(ok, why, closed=False):
        return PathPlanVerification(ok,why,claimed,closed,current,meter.used,
                                    tuple(sorted(required)),tuple(sorted(unresolved)),
                                    tuple(sorted(conflicts)),tuple(active),tuple(inactive),
                                    missing_guard_paths=tuple(missing_guards),
                                    conflicting_guard_paths=tuple(conflicting_guards),
                                    observed_inactive_paths=tuple(observed_inactive))

    # Check bounded result shapes before hashing or traversing. This verifier
    # only accepts the current known PathPlan schema.
    v = result.view
    if (not isinstance(v, GraphView) or type(claimed) is not bool or not _name(result.status) or
            not isinstance(result.plan_cost, PlanCost) or
            any(type(x) is not int or x<0 for x in vars(result.plan_cost).values()) or
            type(result.trie_nodes) is not int or result.trie_nodes<0 or
            type(result.cache_hits) is not int or result.cache_hits<0 or
            type(v.roles) is not tuple or type(v.seeds) is not tuple or
            type(v.edges) is not tuple or type(v.slots) is not tuple or
            len(v.edges)>budget.max_edges or len(v.slots)>budget.max_lookups+1 or
            len(plan.paths)>limits.max_paths or
            any(len(p.chain)>limits.max_path_length for p in plan.paths) or
            any(type(x) is not tuple or len(x)>len(plan.paths) or
                not all(map(_name,x))
                for x in (result.active_paths,result.inactive_paths,result.stale_paths)) or
            type(result.conflict_slots) is not tuple or
            len(result.conflict_slots)>len(v.slots) or
            any(type(k) is not tuple or len(k)!=2 or not all(map(_name,k))
                for k in result.conflict_slots) or
            len(set(result.conflict_slots))!=len(result.conflict_slots)):
        return finish(False,"shape_or_plan_limit")
    try:
        # Charge declaration tokens and actual version checks before traversing.
        meter.charge(1+sum(1+len(p.chain)+(2 if p.guard else 0) for p in plan.paths))
        if (plan.digest != expected_plan_digest or
                result.plan_digest != expected_plan_digest):
            return finish(False,"unauthorized_plan_declaration")
        if expected_receipt is not None:
            if type(expected_receipt) is not str or result.receipt!=expected_receipt:
                return finish(False,"receipt_digest_mismatch")
        if expected_laws is not None:
            if type(expected_laws) is not tuple or len(expected_laws)!=len(plan.paths):
                return finish(False,"law_declaration_mismatch")
            meter.charge(len(expected_laws))
            try:
                wanted=tuple(PathSpec.from_hkb(law) for law in expected_laws)
            except (TypeError,AttributeError,ValueError):
                return finish(False,"invalid_expected_law")
            if wanted!=plan.paths or any(getattr(law,"head",None)!=plan.head for law in expected_laws):
                return finish(False,"law_declaration_mismatch")
        meter.charge()
        scope=world.scope_versions.get(plan.context,"")
        if (owner!=plan.owner or world.version!=plan.generation or
                (plan.expected_scope_version is not None and
                 plan.expected_scope_version!=scope) or
                (v.owner,v.generation,v.context,v.scope_version)!=(owner,world.version,
                                                                  plan.context,scope)):
            return finish(False,"stale_plan_or_view")
        if (v.roles!=plan.roles or v.depth!=max((len(p.chain) for p in plan.paths),default=1)
                or v.complete is not False or v.domain_dispatch is not False):
            return finish(False,"view_declaration_mismatch")
        if len(v.roles)>budget.max_roles:
            return finish(False,"role_budget")
        # Independent static type compatibility: declared path must compose
        # from head domain to head target, guard functional and in-domain.
        role_type,fact_type=_local_component_types(world)
        schema={}
        for pred in v.roles:
            meter.charge()
            role=_require_role(world.schema.get(pred),pred,role_type)
            if role is None or type(role.functional) is not bool:
                return finish(False,"unknown_role")
            schema[pred]=role
        head_role=schema[plan.head]
        meter.charge()
        if world.entities.get(plan.subject)!=head_role.domain:
            # Unknown or ill-typed subject never qualifies a law plan.
            return finish(False,"ill_typed_subject")
        for p in plan.paths:
            kind=head_role.domain
            for pred in p.chain:
                meter.charge()
                role=schema[pred]
                if pred==plan.head or role.domain!=kind:
                    return finish(False,"ill_typed_or_recursive_path")
                kind=role.target
            if kind!=head_role.target:
                return finish(False,"head_target_mismatch")
            if p.guard:
                meter.charge(2)
                pred,obj=p.guard; role=schema[pred]
                if (pred==plan.head or not role.functional or role.domain!=head_role.domain or
                        world.entities.get(obj)!=role.target):
                    return finish(False,"invalid_guard")
            for context,pin in p.fit_versions:
                meter.charge()
                if world.scope_versions.get(context)!=pin:
                    # Even a correctly refused stale extraction is not an
                    # admitted current plan-completeness receipt.
                    return finish(False,"stale_law_pin")
        if not v.seeds:
            if claimed or v.slots or v.edges or result.active_paths or result.inactive_paths:
                return finish(False,"missing_query_seed")
            # No evidence to promote; no actual HKB slot lookup necessary.
            return finish(True,"verified_empty_incomplete")
        if v.seeds!=(SeedHit(plan.subject,None,None),):
            return finish(False,"wrong_query_seed")
    except _Exhausted:
        return finish(False,"verification_work_budget")
    except NoncanonicalHKBComponent as exc:
        return finish(False,str(exc))

    # Independent current-slot validation shares the remaining pooled cap.
    current=verify_current_view(world,v,replace(budget,max_work_units=budget.max_work_units-meter.used),
                                owner=owner,expected_fact_type=fact_type,expected_role_type=role_type)
    if not current.ok:
        return finish(False,"current_view_"+current.reason)
    meter.cap=budget.max_work_units-current.work_units
    try:
        meter.charge(len(v.slots)+len(v.edges))
        by_slot={(s.subject,s.predicate):s for s in v.slots}
        by_edge={e.id:e for e in v.edges}
        state_count=0

        def read(subject,predicate):
            nonlocal state_count
            if state_count>=limits.max_states:
                raise _Exhausted
            meter.charge()
            state_count+=1
            key=(subject,predicate)
            required.add(key)
            slot=by_slot.get(key)
            if slot is None or slot.status=="truncated":
                unresolved.add(key)
                return None,()
            if slot.status=="conflict":
                conflicts.add(key)
                return slot,()
            if slot.status=="missing":
                return slot,()
            meter.charge(len(slot.edge_ids))
            return slot,tuple(by_edge[x] for x in slot.edge_ids)

        head,_=read(plan.subject,plan.head)
        decisive=head is not None and head.status=="conflict"
        if head is not None and not decisive:
            for p in plan.paths:
                meter.charge()
                if p.guard:
                    guard,refs=read(plan.subject,p.guard[0])
                    if guard is None:
                        # Guard remains unresolved; body cannot be admitted.
                        continue
                    meter.charge(len(refs))
                    if guard.status!="observed" or not any(e.object==p.guard[1] for e in refs):
                        inactive.append(p.id)
                        if guard.status=="missing":
                            missing_guards.append(p.id)
                        elif guard.status=="conflict":
                            conflicting_guards.append(p.id)
                        else:
                            observed_inactive.append(p.id)
                        continue
                active.append(p.id)
                # Independent per-declaration traversal, no shared-prefix
                # cache. A state is (explicit path phase, actual subject).
                frontier=(plan.subject,)
                for pred in p.chain:
                    nxt={}
                    for subject in frontier:
                        slot,refs=read(subject,pred)
                        if slot is not None and slot.status=="observed":
                            meter.charge(len(refs))
                            for e in refs:
                                nxt[e.object]=None
                    frontier=tuple(nxt)
        # Compare exact requested footprint to supplied local slot identities.
        meter.charge(len(by_slot)+len(required))
        if not set(by_slot)<=required:
            return finish(False,"unrequested_slot")
        if set(result.conflict_slots)!={k for k,s in by_slot.items() if s.status=="conflict"}:
            return finish(False,"conflict_receipt_mismatch")
        if result.stale_paths:
            return finish(False,"unexpected_stale_receipt")
        if (len(set(result.active_paths))!=len(result.active_paths) or
                len(set(result.inactive_paths))!=len(result.inactive_paths) or
                set(result.active_paths)&set(result.inactive_paths) or
                not set(result.active_paths)<=set(active) or
                not set(result.inactive_paths)<=set(inactive)):
            return finish(False,"activation_receipt_mismatch")
        closed=not unresolved and set(by_slot)==required
        if claimed:
            if not closed:
                return finish(False,"false_complete_omitted_path")
            expected_status="head_conflict" if decisive else "plan_closed"
            if (result.status!=expected_status or tuple(active)!=result.active_paths or
                    tuple(inactive)!=result.inactive_paths):
                return finish(False,"complete_receipt_mismatch",closed)
        elif result.status in ("plan_closed","head_conflict"):
            return finish(False,"false_incomplete_status",closed)
        if world.version!=plan.generation or world.scope_versions.get(plan.context,"")!=scope:
            return finish(False,"stale_plan_or_view")
        return finish(True,"verified_closed_plan" if claimed else "verified_incomplete_plan",closed)
    except _Exhausted:
        return finish(False,"verification_work_budget")
