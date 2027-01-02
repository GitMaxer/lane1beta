"""Opt-in single-source HKB path-read contract for GOA candidate routing.

Only HKB-owned typed laws are accepted by the entry point; a derived answer
is conditional, not a new HKB observation. Pooled counters include declared
law type checks, direct probe, path compile/traversal, independent slot
verification and bounded proof. A failed gate returns no executable result.
"""
from dataclasses import dataclass
from .routing_mode import Mode
from .extraction import (ExtractionBudget, verify_current_view,_local_component_types,
                         _require_role,NoncanonicalHKBComponent)
from .path_extraction import PathPlan, PathSpec, PlanLimits, extract_path_view
from .proofs import Query, Rule, reason
from .path_plan_verify import verify_path_plan
from .linear_path_extraction import linear_applicable, extract_linear_view
from .pooled_stage_core import pooled_stage


@dataclass(frozen=True)
class PathRead:
    owner: str
    generation: str
    context: str
    budget: int
    type_work: int
    direct_work: int
    path_work: int
    verification_work: int
    proof_work: int
    direct_stage: object | None
    plan: object | None
    verified_view: object | None
    result: object | None
    stop: str
    # No HKB write, physical endpoint, or brain state authority here.
    execution_permitted: bool = False
    independent_plan: bool = False
    extraction_operator: str = 'none'

    @property
    def work_units(self):
        return self.type_work+self.direct_work+self.path_work+self.verification_work+self.proof_work


def _budget(cap,max_roles=32):
    return ExtractionBudget(max_work_units=cap,max_candidates=0,max_seeds=1,
        max_roles=max_roles,max_role_checks=cap,max_lookups=cap,max_rows=cap,
        max_edges=min(256,cap),max_nodes=min(128,cap+1))


def read_path(world, *, owner: str, context: str, query: Query, laws: tuple=(),
              budget: int=512, direct_cap:int=90, audit_laws:bool=False,
              independent_plan:bool=True, prefer_linear:bool=True) -> PathRead:
    """Fast observed fact first, exact directed path plan only if needed.

    This API accepts HKB Law objects and checks them against the exact current
    Map. Supplied laws need not be empirically valid; positive composed output
    stays conditional. `audit_laws=True` prohibits a direct fact shortcut.
    No output is a lease, physical permission or new stored fact.
    """
    if type(budget) is not int or budget<0 or type(direct_cap) is not int or direct_cap<0:
        raise ValueError('nonnegative work caps required')
    if type(prefer_linear) is not bool or type(independent_plan) is not bool or type(audit_laws) is not bool or not isinstance(query,Query) or type(laws) is not tuple or len(laws)>32:
        raise ValueError('invalid query/law menu')
    generation=world.version
    type_work=direct_work=path_work=verification_work=proof_work=0
    direct=planned=verified=result=None
    chosen='none'

    def finish(stop):
        out=PathRead(owner,generation,context,budget,type_work,direct_work,path_work,
                    verification_work,proof_work,direct,planned,verified,result,stop,False,
                    bool(independent_plan and verified is not None and verified.ok and getattr(verified,'independently_closed',False)),chosen)
        if out.work_units>budget:
            raise AssertionError('pooled path read exceeded work cap')
        return out
    # Query typed scope/name validation before any evidence reads. The cap
    # covers declared role checks; bounded tuple/token validation is separate.
    required=2+int(query.object is not None)
    if budget<required:return finish('type_budget')
    type_work=required
    try:
        role_type,fact_type=_local_component_types(world)
        role=_require_role(world.schema.get(query.predicate),query.predicate,role_type)
    except NoncanonicalHKBComponent as exc:return finish(str(exc))
    if (role is None or world.entities.get(query.subject)!=role.domain or
            (query.object is not None and world.entities.get(query.object)!=role.target)):
        return finish('ill_typed_query')
    # Direct read resolves the current observed fact; it does not prove laws.
    dcap=min(direct_cap,budget-type_work)
    if dcap>=9:
        chosen='direct'
        direct,_=pooled_stage(world,owner,context,query,(),Mode.FAST,dcap,False)
        direct_work=direct.measured
        if any(x in direct.refusal for x in ("nonexact_HKB_","noncanonical_HKB_","malformed_current_row_type")):
            return finish("direct_refused:"+direct.refusal)
        if direct.result and direct.result.status=='refused':
            result=direct.result;return finish('direct_refused')
        if direct.result and direct.result.status=='fact' and not(audit_laws and laws):
            result=direct.result;return finish('direct_fact')
    if not laws:
        result=direct.result if direct else None
        return finish('no_declared_law')
    remaining=budget-type_work-direct_work
    # Reject stale/foreign laws before allowing guard-based pruning. Source
    # independence and empirical law validity remain HKB's responsibility.
    specs=[];rules=[];ids=set()
    law_type=type(world).lookup.__globals__.get("Law") if role_type is not None else None
    for law in laws:
        if law_type is not None and type(law) is not law_type:
            direct=None;return finish("nonexact_HKB_Law_type")
        # Bounded by native Law path max4 and at most 32 supplied laws. Check
        # shape before counting content; stale pins cannot be skipped by guard.
        try:
            if (type(law.path) is not tuple or not 1<=len(law.path)<=4 or
                    law.head!=query.predicate or law.key in ids or
                    type(law.fit_versions) is not tuple or len(law.fit_versions)>64):
                return finish('invalid_or_competing_head')
            need=2+len(law.path)+(2 if law.guard else 0)+len(law.fit_versions)
            if need>remaining:return finish('law_type_budget')
            remaining-=need;type_work+=need
            if any(world.scope_versions.get(key)!=pin for key,pin in law.fit_versions):
                return finish('stale_law')
            rules.append(Rule.from_hkb(world,law,query.subject));specs.append(PathSpec.from_hkb(law));ids.add(law.key)
        except NoncanonicalHKBComponent as exc:
            direct=None;return finish(str(exc))
        except (AttributeError,KeyError,TypeError,ValueError):
            return finish('invalid_law')
    if world.version!=generation:return finish('snapshot_changed')
    p=PathPlan(owner,generation,context,query.subject,query.predicate,tuple(specs),
               expected_scope_version=world.scope_versions.get(context,''))
    # Half of remaining shared cap is the deterministic path-plan reserve;
    # unspent work flows to verification then proof. Independent verifier
    # checks actual slots; proof independently evaluates all declared rules.
    # Static theorem-based selection; count bounded declaration checks before
    # testing applicability. Not a learned classifier or new geometry.
    select_cost=1+(1+len(specs[0].chain)+int(specs[0].guard is not None) if len(specs)==1 else 0)
    use_linear=False
    if prefer_linear and select_cost<=remaining:
        type_work+=select_cost; remaining-=select_cost
        use_linear=linear_applicable(p)
    chosen='linear' if use_linear else 'trie'
    exp=remaining//2
    authorized_digest=p.digest
    fn=extract_linear_view if use_linear else extract_path_view
    planned=fn(world,p,_budget(exp),owner=owner,limits=PlanLimits())
    path_work=planned.work_units
    if path_work>exp:raise AssertionError('extraction cap exceeded')
    if any(x in planned.status for x in ('nonexact_HKB_','noncanonical_HKB_','malformed_current_row_type')):
        stop=planned.status;planned=None;direct=None;return finish(stop)
    if independent_plan:
        verified=verify_path_plan(world,p,planned,_budget(remaining-path_work),owner=owner,
                                  expected_plan_digest=authorized_digest,expected_laws=laws)
    else:
        # Diagnostic only: this validates present slots, not the declaration
        # coverage. Do not transport a derived result as independently closed.
        verified=verify_current_view(world,planned.view,_budget(remaining-path_work),owner=owner,expected_fact_type=fact_type,expected_role_type=role_type)
    verification_work=verified.work_units
    if not verified.ok:return finish('view_refused:'+verified.reason)
    proof_cap=remaining-path_work-verification_work
    r=reason(planned.view,query,tuple(rules),current_owner=owner,current_generation=generation,
             current_scope_version=world.scope_versions.get(context,''),current_law_versions=world.scope_versions,
             budget=proof_cap,force_rules=True,shared_prefix=True)
    proof_work=r.work
    # A true conflict or stale refusal is permitted even if the remaining
    # unrelated plan was incomplete. A positive conclusion requires closed
    # planned path coverage plus independent complete proof.
    if r.status in ('fact','derived') and (not planned.complete or not r.complete or
            (independent_plan and not verified.independently_closed)):
        return finish('plan_incomplete')
    if world.version!=generation:return finish('snapshot_changed')
    result=r
    return finish(r.status)
