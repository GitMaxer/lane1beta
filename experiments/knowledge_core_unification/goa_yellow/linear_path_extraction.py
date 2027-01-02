"""Optional no-trie/no-slot-cache fast path for a structurally unique chain.

Theorem: for a single ordered chain whose predicates are pairwise distinct
(and distinct from its head and optional guard), a frontier deduplicated by
actual subject can request each (subject,predicate) slot at most once.
Proof: within one phase the frontier is a set; between phases the predicate
differs. Head and guard predicates are outside the body and each read once.
This is a purely structural optimization, not a claim about law validity.
Repeated roles, multiple paths, or overlapping guard/head use the general
path trie instead.
"""
from .extraction import (ExtractionBudget, ExtractionCost, GraphView, SeedHit,
                         SlotEvidence, StaleSnapshot, _Meter, _edge, _slot_status,
                         _local_component_types, _require_role, NoncanonicalHKBComponent)
from .path_extraction import PathPlan, PlannedExtraction, PlanLimits, PlanCost


def linear_applicable(plan: PathPlan):
    if not isinstance(plan,PathPlan) or len(plan.paths)!=1:
        return False
    p=plan.paths[0]
    predicates=(plan.head,)+p.chain+((p.guard[0],) if p.guard is not None else ())
    return len(set(predicates))==len(predicates)


def extract_linear_view(world, plan: PathPlan, budget: ExtractionBudget, *,
                        owner: str, limits: PlanLimits=PlanLimits()) -> PlannedExtraction:
    """Same exact local slot closure as trie, with no possible slot-cache hit.

    Use only when linear_applicable is true. Current Map provenance, atomic
    conflict groups, version pins and every logical cost cap remain active.
    Independent path-plan verification applies without modification.
    """
    if not linear_applicable(plan):
        raise ValueError("linear operator requires one distinct-predicate path")
    if not isinstance(budget,ExtractionBudget) or not isinstance(limits,PlanLimits):
        raise ValueError("explicit extraction and plan limits required")
    scope=world.scope_versions.get(plan.context,"")
    if (owner!=plan.owner or world.version!=plan.generation or
            (plan.expected_scope_version is not None and
             plan.expected_scope_version!=scope)):
        raise StaleSnapshot("owner/generation/scope pin mismatch")
    p=plan.paths[0]
    roles=plan.roles
    ek=tuple(vars(ExtractionCost())); pk=tuple(vars(PlanCost()))
    c={k:0 for k in ek+pk}
    m=_Meter(budget,c)
    nodes=set(); edges=[]; slots=[]; conflicts=[]
    active=[];inactive=[];stale=[];seeds=()
    reasons=set()

    def charge(key,n=1):
        if not m.charge(key,n):
            reasons.add("work_budget")
            return False
        return True

    def finish(decisive=None):
        if world.version!=plan.generation or world.scope_versions.get(plan.context,"")!=scope:
            raise StaleSnapshot("generation/scope changed during linear extraction")
        malformed=any(x.startswith(("nonexact_HKB_","noncanonical_HKB_")) for x in reasons)
        c["accepted_edges"]=0 if malformed else len(edges); c["accepted_nodes"]=0 if malformed else len(nodes)
        ec=ExtractionCost(**{k:c[k] for k in ek})
        pc=PlanCost(**{k:c[k] for k in pk})
        complete=not reasons
        status=decisive if decisive is not None else "plan_closed" if complete else "+".join(sorted(reasons))
        view=GraphView(owner,world.version,plan.context,scope,() if malformed else tuple(edges),() if malformed else tuple(slots),
                       False,"declared_path_view+"+status,() if malformed else seeds,roles,len(p.chain),ec,
                       domain_dispatch=False)
        return PlannedExtraction(view,plan.digest,complete,status,tuple(active),tuple(inactive),
                                 tuple(stale),tuple(sorted(conflicts)),pc,0,0)

    if limits.max_paths<1 or len(p.chain)>limits.max_path_length:
        reasons.add("plan_shape_budget")
        return finish()
    if len(roles)>budget.max_roles:
        reasons.add("role_budget")
        return finish()
    # Same declaration-charge semantics as path trie; structural uniqueness
    # follows from these bounded declared tokens, no extra HKB state read.
    if not charge("declaration_checks",2+len(p.chain)+(2 if p.guard else 0)):
        return finish()
    if not m.can(len(roles)):
        reasons.add("work_budget")
        return finish()
    try:role_type,fact_type=_local_component_types(world)
    except NoncanonicalHKBComponent as exc:
        reasons.add(str(exc));return finish()
    schema={}
    for predicate in roles:
        charge("schema_reads")
        role=world.schema.get(predicate)
        try:_require_role(role,predicate,role_type)
        except NoncanonicalHKBComponent as exc:
            reasons.add(str(exc));return finish()
        if role is None or type(role.functional) is not bool:
            reasons.add("unknown_role")
            return finish()
        schema[predicate]=role
    if budget.max_seeds<1 or budget.max_nodes<1:
        reasons.add("seed_budget")
        return finish()
    if not charge("seed_checks"):
        return finish()
    if world.entities.get(plan.subject) is None:
        reasons.add("unknown_seed")
        return finish()
    seeds=(SeedHit(plan.subject,None,None),); nodes.add(plan.subject)

    def read(subject,predicate):
        if c["role_checks"]>=budget.max_role_checks:
            reasons.add("role_check_budget")
            return None,()
        if not charge("role_checks"):
            return None,()
        role=schema[predicate]
        if world.entities.get(subject)!=role.domain:
            reasons.add("ill_typed_path")
            return None,()

        def truncated(why):
            reasons.add(why)
            slot=SlotEvidence(subject,predicate,role.functional,"truncated",())
            if len(slots)<budget.max_lookups+1:
                slots.append(slot)
            return slot,()

        if c["lookups"]>=budget.max_lookups:
            return truncated("lookup_budget")
        if not charge("lookups"):
            return truncated("work_budget")
        rows=world.lookup(plan.context,subject,predicate)
        if type(rows) is not tuple:
            raise ValueError("HKB lookup must return immutable tuple")
        n=len(rows)
        if n>min(budget.max_rows-c["rows_inspected"],budget.max_edges-len(edges)):
            c["rows_skipped_before_inspection"]+=n
            return truncated("row_or_edge_budget")
        if not m.can(n):
            c["rows_skipped_before_inspection"]+=n
            return truncated("work_budget")
        group=[]
        for row in rows:
            charge("rows_inspected")
            if fact_type is not None and type(row) is not fact_type:
                return truncated("nonexact_HKB_Fact_type")
            e=_edge(world,row,subject,predicate,plan.context,scope,role)
            if group and group[-1].id>=e.id:
                raise ValueError("noncanonical or duplicate observation identity")
            group.append(e)
        new={e.object for e in group}-nodes
        if len(nodes)+len(new)>budget.max_nodes:
            return truncated("node_budget")
        status=_slot_status(group,role.functional)
        sl=SlotEvidence(subject,predicate,role.functional,status,tuple(e.id for e in group))
        slots.append(sl)
        edges.extend(group)
        nodes.update(new)
        if status=="conflict":
            conflicts.append((subject,predicate))
        return sl,tuple(group)

    head,_=read(plan.subject,plan.head)
    if head is None or head.status=="truncated":
        return finish()
    if head.status=="conflict":
        return finish("head_conflict")
    for context,pin in p.fit_versions:
        if not charge("pin_checks"):
            return finish()
        if world.scope_versions.get(context)!=pin:
            stale.append(p.id); reasons.add("stale_path_law")
            return finish()
    if p.guard:
        if not charge("guard_checks"):
            return finish()
        predicate,value=p.guard
        role=schema[predicate]
        if not role.functional or world.entities.get(value)!=role.target:
            reasons.add("invalid_guard")
            return finish()
        sl,refs=read(plan.subject,predicate)
        if sl is None or sl.status=="truncated":
            return finish()
        if sl.status=="conflict" or not any(e.object==value for e in refs):
            inactive.append(p.id)
            return finish()
    active.append(p.id)
    frontier=(plan.subject,)
    for phase,predicate in enumerate(p.chain):
        nxt={}
        for subject in frontier:
            if c["state_steps"]>=limits.max_states:
                reasons.add("state_budget")
                return finish()
            if not charge("state_steps"):
                return finish()
            sl,refs=read(subject,predicate)
            if "nonexact_HKB_Fact_type" in reasons:return finish()
            if sl is None or sl.status!="observed" or phase==len(p.chain)-1:
                continue
            if not charge("transition_edges",len(refs)):
                return finish()
            for e in refs:
                nxt[e.object]=None
        frontier=tuple(nxt)
        if not frontier:
            break
    return finish()
