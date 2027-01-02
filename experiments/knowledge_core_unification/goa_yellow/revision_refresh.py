"""Fresh revision requalification of query-local path hints, never stale reuse.

A previous complete PathRead suggests which exact slots to inspect, but has
no authority in a new Map generation. Every hinted current slot is read,
compared and rebuilt with current pins. New law pins must be explicitly
supplied by the caller/HKB; GOA does not repin laws. The current authorized
PathPlan is independently verified and its proof rerun. Missing or changed
slots fail closed; a caller may then perform a normal fresh read.
"""
from dataclasses import dataclass, replace, fields
from .path_read import PathRead
from .path_extraction import PathPlan,PathSpec,PlannedExtraction,PlanCost
from .path_plan_verify import verify_path_plan
from .extraction import (ExtractionBudget,ExtractionCost,GraphView,SlotEvidence,SeedHit,
                         _edge,_slot_status)
from .proofs import Query,Rule,reason,MAX_WORK

@dataclass(frozen=True)
class RevisionRefresh:
    owner:str
    context:str
    prior_generation:str
    current_generation:str
    budget:int
    status:str
    reason:str
    refresh_work:int
    verification_work:int
    proof_work:int
    plan:PlannedExtraction|None
    verified:object|None
    result:object|None
    changed_slot:tuple[str,str]|None=None
    execution_permitted:bool=False
    @property
    def work_units(self):return self.refresh_work+self.verification_work+self.proof_work

class _Cap(Exception):pass

def refresh_revision(world,prior:PathRead,*,owner:str,context:str,query:Query,
                     previous_laws:tuple,current_laws:tuple,budget:int) -> RevisionRefresh:
    if type(budget) is not int or not 0<=budget<=MAX_WORK:raise ValueError('bounded work cap required')
    if not isinstance(prior,PathRead) or not isinstance(query,Query) or type(previous_laws) is not tuple or type(current_laws) is not tuple:
        raise ValueError('explicit prior and HKB law menus required')
    current=world.version;rw=vw=pw=0;pnew=verified=result=None;changed=None
    def finish(status,why):
        if rw+vw+pw>budget:raise AssertionError('refresh exceeded cap')
        return RevisionRefresh(owner,context,prior.generation,current,budget,status,why,rw,vw,pw,pnew,verified,result,changed)
    def pay(n=1):
        nonlocal rw
        if rw+n>budget:raise _Cap
        rw+=n
    if (prior.owner!=owner or prior.context!=context or not prior.independent_plan or prior.plan is None or
        not prior.plan.complete or prior.plan.view.owner!=owner or prior.plan.view.context!=context or
        prior.plan.view.generation!=prior.generation):
        return finish('refused','prior_not_closed_hint')
    if current==prior.generation:return finish('refused','not_a_new_generation')
    if not previous_laws or len(previous_laws)!=len(current_laws) or len(current_laws)>32:
        return finish('refused','changed_law_menu')
    oldv=prior.plan.view
    if len(oldv.edges)>256 or len(oldv.slots)>512 or len(oldv.roles)>32:
        return finish('refused','prior_shape_limit')
    try:
        # Prior digest binds the hinted declaration, not current authority.
        for old,new in zip(previous_laws,current_laws):
            pay(4+len(old.path)+len(new.path)+(2 if old.guard else 0)+(2 if new.guard else 0))
            if ((old.key,old.path,old.head,old.guard,old.sources)!=(new.key,new.path,new.head,new.guard,new.sources)
                   or new.head!=query.predicate):
                return finish('refused','changed_law_structure')
            for k,v in new.fit_versions:
                pay()
                if world.scope_versions.get(k)!=v:return finish('refused','stale_current_law')
        oldplan=PathPlan(owner,prior.generation,context,query.subject,query.predicate,
                         tuple(PathSpec.from_hkb(l) for l in previous_laws),oldv.scope_version)
        pay(1+len(oldplan.roles))
        if oldplan.digest!=prior.plan.plan_digest:
            return finish('refused','prior_declaration_mismatch')
        newplan=PathPlan(owner,current,context,query.subject,query.predicate,
                         tuple(PathSpec.from_hkb(l) for l in current_laws),world.scope_versions.get(context,''))
        rules=tuple(Rule.from_hkb(world,l,query.subject) for l in current_laws)
        pay(len(oldv.edges)+len(oldv.slots))
        byid={e.id:e for e in oldv.edges};seen=set();edges=[];slots=[]
        if len(byid)!=len(oldv.edges):return finish('refused','duplicate_hint')
        for slot in oldv.slots:
            pay(3)  # slot key/typed schema/lookup
            key=(slot.subject,slot.predicate)
            if key in seen or slot.status=='truncated':return finish('refused','partial_or_duplicate_hint')
            seen.add(key)
            role=world.schema.get(slot.predicate)
            if role is None or world.entities.get(slot.subject)!=role.domain or role.functional!=slot.functional:
                changed=key;return finish('unresolved','slot_schema_changed')
            rows=world.lookup(context,slot.subject,slot.predicate)
            if type(rows) is not tuple or len(rows)!=len(slot.edge_ids):
                changed=key;return finish('unresolved','slot_changed')
            # Atomically reserve all row reads + comparisons, no partial
            # qualified group from a changed or truncated current lookup.
            pay(2*len(rows))
            group=[]
            for f,eid in zip(rows,slot.edge_ids):
                fresh=_edge(world,f,slot.subject,slot.predicate,context,newplan.expected_scope_version,role)
                prior_row=byid.get(eid)
                if prior_row is None or replace(prior_row,version=current,scope_version=newplan.expected_scope_version)!=fresh:
                    changed=key;return finish('unresolved','slot_changed')
                group.append(fresh)
            if _slot_status(group,role.functional)!=slot.status:
                changed=key;return finish('unresolved','slot_changed')
            edges.extend(group);slots.append(SlotEvidence(slot.subject,slot.predicate,role.functional,slot.status,tuple(e.id for e in group)))
        if world.version!=current:return finish('refused','snapshot_changed')
        # This is a newly assembled refresh candidate, not an old extraction
        # receipt. Actual refresh work is separately reported; do not pretend
        # trie/cache steps occurred. The independent verifier checks current
        # declaration coverage and all active/inactive/conflict metadata.
        candidate=GraphView(owner,current,context,newplan.expected_scope_version,tuple(edges),tuple(slots),False,
                            'fresh_revision_slot_requalification',(SeedHit(query.subject,None,None),),
                            newplan.roles,oldv.depth,ExtractionCost(),domain_dispatch=False)
        pnew=PlannedExtraction(candidate,newplan.digest,True,prior.plan.status,prior.plan.active_paths,
                              prior.plan.inactive_paths,(),prior.plan.conflict_slots,PlanCost(),0,0)
        rem=budget-rw
        vb=ExtractionBudget(max_work_units=rem,max_candidates=0,max_seeds=1,max_roles=32,
                            max_role_checks=rem,max_lookups=rem,max_rows=rem,max_edges=256,max_nodes=128)
        verified=verify_path_plan(world,newplan,pnew,vb,owner=owner,expected_plan_digest=newplan.digest,
                                  expected_laws=current_laws)
        vw=verified.work_units
        if not verified.ok or not verified.independently_closed:return finish('refused_or_unresolved','fresh_plan:'+verified.reason)
        r=reason(pnew.view,query,rules,current_owner=owner,current_generation=current,
                 current_scope_version=newplan.expected_scope_version,current_law_versions=world.scope_versions,
                 budget=budget-rw-vw,force_rules=True,shared_prefix=True)
        pw=r.work
        if world.version!=current:return finish('refused','snapshot_changed')
        result=r
        return finish(r.status,'fresh_requalified_proof')
    except _Cap:return finish('unresolved','refresh_budget')
    except (ValueError,TypeError,AttributeError,KeyError):return finish('refused','invalid_hint_or_current_law')
