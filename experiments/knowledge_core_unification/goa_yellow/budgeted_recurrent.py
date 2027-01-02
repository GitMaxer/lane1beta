"""Optional actual-HKB recurrent proof with final-verification reservation.

Both arms use trusted exact Map extenders rather than an arbitrary expansion
callback. The proof engine validates local slot structure each round; exact
extenders preserve closed evidence. A separate live final verification is
mandatory before returning a definitive semantic result. Hypotheses remain
provisional; no HKB write or native execution authority.
"""
from dataclasses import dataclass,replace
from hashlib import sha256
import json

from .extraction import (ExtractionBudget,GraphRequest,extract_view,extend_view,
                         verify_current_view)
from .hkb_direct import HKBReadBinding,PINNED_CORE_SHA256,_binding_current
from .proofs import Query,Rule,reason,MAX_WORK
from .verified_map_lease import QueryToken,issue_verified_lease


@dataclass(frozen=True)
class BudgetedRecurrentRead:
    owner: str
    generation: str
    context: str
    budget: int
    mode: str
    type_work: int
    seed_work: int
    issue_work: int
    reserve_work: int
    proof_work: int
    extension_work: int
    final_work: int
    rounds: tuple
    result: object | None
    view: object | None
    stop: str
    final_verified: bool
    execution_permitted: bool=False

    @property
    def work_units(self):
        return (self.type_work+self.seed_work+self.issue_work+self.reserve_work+
                self.proof_work+self.extension_work+self.final_work)


def _ordinary_final_bound(view):
    # All views in this runner are incomplete. Independent verifier checks
    # every admitted edge twice, each slot validation+schema+traversal, each
    # closed lookup, each declared role and seed.
    S=len(view.slots);E=len(view.edges)
    C=sum(s.status!="truncated" for s in view.slots)
    return 2*E+3*S+C+len(view.roles)+len(view.seeds)


def recurrent_budgeted_hkb(binding:HKBReadBinding,world,query:Query,laws:tuple,*,
                           owner:str,context:str,budget:int,shape:ExtractionBudget,
                           mode:str="lease",max_rounds:int=8,force_rules:bool=True):
    """Actual semantic missing-slot search with exact protected final reserve.

    lease uses same-process exact immutable Map identity + QueryToken and
    projected final verification cost. ordinary uses exact current incomplete
    view cost plus metered actual indexed row-count preview for reachable
    unresolved targets, followed by ordinary full prior re-verification.
    Both precharge proof rounds against remaining total minus final reserve.
    No unrequested communication or whole-HKB scan.
    """
    if (not isinstance(binding,HKBReadBinding) or binding.source_sha256!=PINNED_CORE_SHA256 or
            not _binding_current(binding) or type(world) is not binding.map_type):
        raise ValueError("actual pinned HKB binding and Map required")
    if (not isinstance(query,Query) or type(laws) is not tuple or len(laws)>32 or
            type(budget) is not int or not 0<=budget<=MAX_WORK or type(max_rounds) is not int or
            not 1<=max_rounds<=16 or type(force_rules) is not bool or
            not isinstance(shape,ExtractionBudget) or mode not in ("lease","ordinary","ordinary_rowcap")):
        raise ValueError("invalid bounded recurrent request")
    generation=world.version
    scope=world.scope_versions.get(context,"")
    type_work=seed_work=issue_work=reserve_work=proof_work=extension_work=final_work=0
    rounds=[];view=None;last=None;verified=False
    def used():
        return type_work+seed_work+issue_work+reserve_work+proof_work+extension_work+final_work
    def finish(stop,result=None):
        out=BudgetedRecurrentRead(owner,generation,context,budget,mode,type_work,seed_work,
                                 issue_work,reserve_work,proof_work,extension_work,final_work,
                                 tuple(rounds),result,view,stop,verified)
        if out.work_units>budget:
            raise AssertionError("pooled recurrent budget exceeded")
        return out
    # Same actual owner law typing and pin checks for both comparators.
    qcost=2+int(query.object is not None)
    if qcost>budget:return finish("type_budget")
    type_work=qcost
    role=world.schema.get(query.predicate)
    if (role is None or world.entities.get(query.subject)!=role.domain or
            (query.object is not None and world.entities.get(query.object)!=role.target)):
        return finish("ill_typed_query")
    rules=[];ids=set();roles={query.predicate}
    for l in laws:
        if (type(l) is not binding.law_type or l.head!=query.predicate or l.key in ids or
                type(l.path) is not tuple or not 1<=len(l.path)<=4 or
                len(l.fit_versions)>64):
            return finish("invalid_law")
        need=2+len(l.path)+(2 if l.guard else 0)+len(l.fit_versions)
        if used()+need>budget:return finish("law_type_budget")
        type_work+=need
        if any(world.scope_versions.get(k)!=pin for k,pin in l.fit_versions):
            return finish("stale_law")
        try:
            rules.append(Rule.from_hkb(world,l,query.subject))
        except (ValueError,TypeError,KeyError,AttributeError):
            return finish("invalid_law")
        ids.add(l.key);roles.update(l.path)
        if l.guard:roles.add(l.guard[0])
    if len(roles)>shape.max_roles:return finish("role_budget")
    roles=tuple(sorted(roles))
    request=GraphRequest(owner,generation,context,(query.predicate,),1,
                         subjects=(query.subject,),expected_scope_version=scope,
                         domain_dispatch=False)
    initial=extract_view(world,request,replace(shape,max_work_units=min(shape.max_work_units,
                                                                      budget-used())),owner=owner)
    seed_work=initial.cost.work_units
    view=replace(initial,roles=roles,complete=False,reason="head_only_seed")
    token=QueryToken(sha256(json.dumps((owner,generation,context,query.subject,query.predicate,
                                        query.object,tuple(l.key for l in laws)),
                                       separators=(",",":")).encode()).hexdigest())
    lease=None
    if mode=="lease":
        issued=issue_verified_lease(binding,world,view,replace(shape,max_work_units=min(
            shape.max_work_units,budget-used())),owner=owner,token=token)
        issue_work=issued.work_units;lease=issued.lease
        if lease is None:return finish("issue_"+issued.status)
    else:
        iv=verify_current_view(world,view,replace(shape,max_work_units=min(
            shape.max_work_units,budget-used())),owner=owner)
        issue_work=iv.work_units
        if not iv.ok:return finish("issue_"+iv.reason)
    stop="round_limit"
    for round_index in range(max_rounds):
        if world.version!=generation or world.scope_versions.get(context,"")!=scope:
            return finish("snapshot_changed")
        if mode=="lease":
            F=lease.final_work_bound()
        else:
            # Cost of local slot shape/status scan for exact ordinary reserve.
            check=len(view.slots)+1
            F=_ordinary_final_bound(view)
            if budget-used()<F+check:
                stop="final_reserve_budget";break
            reserve_work+=check
        available=budget-used()
        if available<=F:
            stop="final_reserve_budget";break
        last=reason(view,query,tuple(rules),current_owner=owner,current_generation=generation,
                    current_scope_version=scope,current_law_versions=world.scope_versions,
                    budget=available-F,force_rules=bool(force_rules and laws),shared_prefix=True)
        proof_work+=last.work
        rounds.append(last)
        if last.status!="hypothesis" or not last.unresolved:
            stop=last.status;break
        if round_index+1==max_rounds:
            break
        targets=tuple((k.subject,k.predicate) for k in last.unresolved)
        available=budget-used()
        if mode=="lease":
            x=lease.extend(world,targets,shape,owner=owner,token=token,expected_view=view,
                           max_total_work_units=available,reserve_final=True)
            extension_work+=x.work_units
        elif mode=="ordinary_rowcap":
            # Other strong ordinary baseline: no preview lookups. Conservative
            # exact current final-work bound and worst K new slots/n rows.
            k=min(len(targets),shape.max_lookups,shape.max_role_checks,
                  max(0,(available-2*F)//7))
            if k<=0:
                stop="final_reserve_budget";break
            n=max(0,(available-2*F-7*k)//3)
            eb=replace(shape,max_roles=min(shape.max_roles,k),max_role_checks=k,max_lookups=k,
                       max_rows=min(shape.max_rows,n),max_edges=min(shape.max_edges,n),
                       max_work_units=min(shape.max_work_units,3*k+n))
            x=extend_view(world,view,targets[:k],eb,owner=owner,verification_budget=shape,
                          max_total_work_units=F+eb.max_work_units)
            extension_work+=x.work_units
        else:
            # Ordinary strong control uses metered indexed cardinality
            # previews on currently reachable unresolved targets. It still
            # independently re-verifies the whole prior view before extension.
            # Previews use tuple length only, never inspect hidden row contents;
            # projected final growth is <=2n+4 per newly closed slot.
            reachable_cost=len(view.seeds)+len(view.edges)
            if available<F+reachable_cost:
                stop="final_reserve_budget";break
            reserve_work+=reachable_cost;available-=reachable_cost
            reachable={h.subject for h in view.seeds}
            reachable.update(e.object for e in view.edges)
            selected=[];row_count=0;growth=0;preview_calls=0
            for subject,predicate in targets:
                if (len(selected)>=shape.max_lookups or len(selected)>=shape.max_role_checks or
                        preview_calls>=shape.max_lookups):
                    break
                # Preserve the already selected batch's prior verification,
                # incremental work and projected final bound before spending
                # another preview unit. No later preview can consume its held
                # work reservation.
                held=(2*F+3*len(selected)+row_count+growth if selected else F)
                if available<held+1:
                    break
                reserve_work+=1;available-=1  # local subject/role membership
                if subject not in reachable or predicate not in roles:
                    continue
                if available<held+1:
                    break
                reserve_work+=1;available-=1  # schema/domain check
                spec=world.schema.get(predicate)
                if spec is None or world.entities.get(subject)!=spec.domain:
                    continue
                if available<held+1:
                    break
                reserve_work+=1;available-=1  # actual indexed lookup cardinality
                preview_calls+=1
                rows=world.lookup(context,subject,predicate)
                if type(rows) is not tuple:
                    return finish("invalid_actual_slot")
                n=len(rows)
                if row_count+n>shape.max_rows or row_count+n>shape.max_edges:
                    continue
                k=len(selected)+1;nr=row_count+n;ng=growth+2*n+4
                if available<2*F+3*k+nr+ng:
                    continue
                selected.append((subject,predicate));row_count=nr;growth=ng
            if not selected:
                stop="final_reserve_budget";break
            eb=replace(shape,max_roles=min(shape.max_roles,len(selected)),
                       max_role_checks=min(shape.max_role_checks,len(selected)),
                       max_lookups=min(shape.max_lookups,len(selected)),
                       max_rows=min(shape.max_rows,row_count),max_edges=min(shape.max_edges,row_count),
                       max_work_units=min(shape.max_work_units,3*len(selected)+row_count))
            combined=F+eb.max_work_units
            x=extend_view(world,view,tuple(selected),eb,owner=owner,verification_budget=shape,
                          max_total_work_units=combined)
            extension_work+=x.work_units
        if x.status=="refused":
            stop="extension_refused";break
        if x.view.view_digest==view.view_digest:
            stop="no_progress";break
        # Both exact trusted extenders preserve all old closed slots; the next
        # proof's local Index independently validates structural consistency.
        view=x.view
    # Never consume final reserve for a new proof. If an expansion was not
    # evaluated, its last old-view proof remains a diagnostic only.
    remaining=budget-used()
    if remaining<0:raise AssertionError("reserve invariant broken")
    final_budget=replace(shape,max_work_units=min(shape.max_work_units,remaining))
    if mode=="lease":
        f=lease.finalize(world,final_budget,owner=owner,token=token,expected_view=view)
        final_work=f.work_units;verified=f.ok
    else:
        f=verify_current_view(world,view,final_budget,owner=owner)
        final_work=f.work_units;verified=f.ok
    if not verified:
        return finish("final_"+f.reason)
    if last is None or last.view_digest!=view.view_digest:
        return finish("unconsumed_expansion" if last is not None else stop)
    return finish(stop,last)
