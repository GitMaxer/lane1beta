"""Read-only evidence obligations, never HKB facts or write authorization.

Plan from a current conditional proof and declared HKB source-group support.
A repair refers only to the same *already observed* logical premise/guard
shape. A head target refers only to a conditional derived value. An absent
slot is a lookup need, never an invented relation or negative observation.
Prospective sufficiency is relative to declared Laws and source groups; a
scope revision that stales any fitted law requires external revalidation.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json

from .proofs import Query, Receipt, MAX_WORK, MAX_RULES
from .source_support import SourceSupportResult, support_hkb

MAX_REPAIR_STATES=4096
MAX_OBLIGATIONS=256
MAX_REPAIR_CACHE=32


@dataclass(frozen=True,order=True)
class ClaimKey:
    subject:str
    predicate:str
    object:str


@dataclass(frozen=True)
class StepChoice:
    key:ClaimKey
    receipt:Receipt
    blocked:bool
    use:str  # guard / premise


@dataclass(frozen=True)
class RepairPath:
    object:str
    steps:tuple[StepChoice,...]
    repairs:frozenset[ClaimKey]


@dataclass(frozen=True)
class EvidenceObligation:
    id:str
    kind:str
    owner:str
    generation:str
    context:str
    scope_version:str
    subject:str
    predicate:str
    object:str | None
    epistemic_status:str
    current_receipts:tuple[Receipt,...]
    source_exclusions:tuple[str,...]
    # Future externally observed groups fulfilling these obligations must ALSO
    # be excluded. No future source group name is fabricated by GOA.
    exclude_sources_from:tuple[str,...]=()
    depends_on:tuple[str,...]=()
    law:str | None=None
    uses:tuple[str,...]=()
    expected_version:str | None=None
    current_version:str | None=None
    execution_permitted:bool=False
    write_permitted:bool=False


@dataclass(frozen=True)
class EvidencePlan:
    object:str
    current_status:str
    route:str
    law:str
    obligations:tuple[str,...]
    external_observation_count:int
    minimum_in_examined_model:bool
    sufficient_under_current_law_declarations:bool
    requires_law_revalidation:bool
    existing_head_source:str | None
    # Sufficiency only for this value's declared independent support, not all
    # competing relation values or a native response.
    execution_permitted:bool=False


@dataclass(frozen=True)
class ObligationResult:
    status:str
    reason:str
    support:SourceSupportResult
    obligations:tuple[EvidenceObligation,...]
    plans:tuple[EvidencePlan,...]
    work:int
    planning_work:int
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False


class _Exhausted(Exception):pass
class _StateBound(Exception):pass


class _Meter:
    def __init__(self,cap):self.cap=cap;self.work=0
    def charge(self,n=1):
        if self.work+n>self.cap:raise _Exhausted
        self.work+=n


def _receipt(e):return Receipt(e.id,e.source,e.version,e.scope_version)

def _digest(value):return sha256(json.dumps(value,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode()).hexdigest()


class _Index:
    def __init__(self,view,meter):
        self.edges={};self.slots={};self.groups={}
        for e in view.edges:
            meter.charge();self.edges[e.id]=e
        for s in view.slots:
            meter.charge();self.slots[s.subject,s.predicate]=s
            if s.status!='observed':continue
            groups={}
            for eid in s.edge_ids:
                meter.charge();e=self.edges[eid]
                groups.setdefault(e.object,[]).append(e)
            for obj,rows in groups.items():self.groups[ClaimKey(s.subject,s.predicate,obj)]=tuple(rows)
    def observed(self,subject,predicate,meter):
        meter.charge()
        slot=self.slots.get((subject,predicate))
        if slot is None or slot.status!='observed':return ()
        # Use the actual observed rows, never synthesize an absent role value.
        found={}
        for eid in slot.edge_ids:
            meter.charge();e=self.edges[eid];found.setdefault(e.object,[]).append(e)
        return tuple((ClaimKey(subject,predicate,obj),tuple(found[obj])) for obj in sorted(found))
    def receipts(self,key,meter):
        rows=self.groups.get(key,());meter.charge(len(rows))
        return tuple(_receipt(e) for e in rows)
    def slot_receipts(self,subject,predicate,meter):
        slot=self.slots.get((subject,predicate));meter.charge()
        if slot is None:return ()
        meter.charge(len(slot.edge_ids));return tuple(_receipt(self.edges[eid]) for eid in slot.edge_ids)


def _choice(key,rows,blocked,use,meter):
    # Any current allowed source suffices for this actual logical shape.
    # Otherwise one externally corroborating observation of that SAME shape
    # is the explicit hypothetical repair. No missing edge is traversed.
    for e in rows:
        meter.charge()
        if e.source not in blocked:return StepChoice(key,_receipt(e),False,use)
    return StepChoice(key,_receipt(rows[0]),True,use)


def _insert_state(states,node,repairset,steps,meter):
    bucket=states.setdefault(node,{})
    # At equal entity and rule position, a subset repair set dominates its
    # superset because all future repair unions are monotone. Keep a single
    # deterministic actual-receipt path per retained repair set.
    for old in tuple(bucket):
        meter.charge()
        if old<=repairset:return 0
    removed=0
    for old in tuple(bucket):
        meter.charge()
        if repairset<old:del bucket[old];removed+=1
    bucket[repairset]=steps
    return 1-removed


def _repair_paths(index,subject,law,blocked,meter):
    """Exact bounded minimum distinct same-shape repair paths by endpoint."""
    guards=();required=frozenset()
    if law.guard is not None:
        p,value=law.guard
        group=next(((k,rows) for k,rows in index.observed(subject,p,meter) if k.object==value),None)
        if group is None:return {}  # inactive/missing guard, not an invented path
        g=_choice(*group,blocked,'guard',meter);guards=(g,)
        if g.blocked:required=frozenset((g.key,))
    frontier={subject:{required:guards}}
    for predicate in law.path:
        nxt={};state_count=0
        for entity in sorted(frontier):
            options=tuple(_choice(key,rows,blocked,'premise',meter)
                          for key,rows in index.observed(entity,predicate,meter))
            for repairset,steps in sorted(frontier[entity].items(),key=lambda x:(len(x[0]),tuple(sorted(x[0])))):
                for choice in options:
                    meter.charge();key=choice.key
                    repairs=repairset|{key} if choice.blocked else repairset
                    state_count+=_insert_state(nxt,key.object,frozenset(repairs),(*steps,choice),meter)
                    if state_count>MAX_REPAIR_STATES:raise _StateBound
        frontier=nxt
        if not frontier:break
    out={}
    for obj,paths in sorted(frontier.items()):
        meter.charge(len(paths))
        repairs=min(paths,key=lambda r:(len(r),tuple(sorted(r))))
        out[obj]=RepairPath(obj,paths[repairs],repairs)
    return out


def evidence_obligations(world,view,query:Query,laws:tuple,*,owner:str,
                         verification_budget,extension_budget,budget:int,
                         support_cap:int|None=None,bitset:bool=False,
                         complement:bool=True,backpointers:bool=False,
                         blockers:bool=False)->ObligationResult:
    """Return exact externally checkable needs, not observations or actions.

    All planning is within one actual immutable owner/generation/scope. To
    fulfill a plan, an external authority must supply verified observation(s)
    under a new HKB generation; GOA does not append or re-fit anything. Adding
    a matching receipt is conditionally sufficient only when declared source
    constraints hold and no law's fit pin is invalidated by that scope revision.
    """
    if type(budget) is not int or not 0<=budget<=MAX_WORK:raise ValueError('invalid obligation work cap')
    if support_cap is None:support_cap=budget
    if type(support_cap) is not int or not 0<=support_cap<=budget:raise ValueError('invalid support cap')
    if not isinstance(query,Query) or query.object is not None:raise ValueError('query all relation values')
    if type(laws) is not tuple or not laws or len(laws)>MAX_RULES:raise ValueError('bounded law tuple required')
    support=support_hkb(world,view,query,laws,owner=owner,
                        verification_budget=verification_budget,extension_budget=extension_budget,
                        budget=support_cap,bitset=bitset,complement=complement,
                        backpointers=backpointers,blockers=blockers)
    meter=_Meter(budget-support.work)
    current=support.base.view
    proof=support.base.reason.final if support.base.reason is not None else None
    obligations={};plans=[];order=[]
    # Any law pinning the edited scope becomes stale on a Map.revise in that
    # scope, even when that law was inactive or not selected for this value.
    revalidate=tuple(sorted(l.key for l in laws if any(s==current.context for s,_ in l.fit_versions)))

    def finish(status,why,complete=False):
        return ObligationResult(status,why,support,tuple(obligations[x] for x in order),
                                tuple(plans),support.work+meter.work,meter.work,complete)

    def make(kind,subject,predicate,obj,epistemic,receipts=(),exclusions=(),
             source_dependencies=(),depends=(),law=None,uses=(),context=None,
             scope_version=None,expected_version=None,current_version=None):
        context=current.context if context is None else context
        scope_version=current.scope_version if scope_version is None else scope_version
        exclusions=tuple(sorted(set(exclusions)));source_dependencies=tuple(sorted(set(source_dependencies)))
        depends=tuple(sorted(set(depends)));uses=tuple(sorted(set(uses)))
        meter.charge(1+len(receipts)+len(exclusions)+len(source_dependencies)+len(depends)+len(uses))
        # Exact observation need dedup: the same shape/exclusions and future
        # source dependencies may serve multiple laws or premise/guard uses.
        # Preserve law provenance in each plan, and merge uses on admission.
        observation=kind in ('premise_alternative','guard_alternative','head_observation','independent_head_source')
        identity_kind='premise_or_guard_alternative' if kind in ('premise_alternative','guard_alternative') else kind
        key=(identity_kind,current.owner,current.generation,context,scope_version,subject,predicate,obj,epistemic,
             tuple((r.id,r.source,r.version,r.scope_version) for r in receipts),exclusions,source_dependencies,depends,
             None if observation else law,() if observation else uses,expected_version,current_version)
        ident=_digest(key)
        return EvidenceObligation(ident,kind,current.owner,current.generation,context,scope_version,
                                  subject,predicate,obj,epistemic,receipts,exclusions,
                                  source_dependencies,depends,law,uses,expected_version,current_version)

    def admit(items):
        new={x.id:x for x in items if x.id not in obligations}
        if len(obligations)+len(new)>MAX_OBLIGATIONS:raise _StateBound
        # Preserve dependency/topological order as emitted by a plan. Exact
        # duplicate obligations across values are referenced, not duplicated.
        for x in items:
            if x.id not in obligations:obligations[x.id]=x;order.append(x.id)
            else:
                old=obligations[x.id]
                uses=tuple(sorted(set(old.uses)|set(x.uses)))
                kind='guard_alternative' if 'guard' in uses and old.kind in ('premise_alternative','guard_alternative') else old.kind
                obligations[x.id]=replace(old,kind=kind,uses=uses,law=old.law if old.law==x.law else None)

    try:
        # Handle stale/conflict/budget epistemic conditions before generating
        # any prospective positive target. Stale view receipts are not reused.
        if support.status=='refused':
            if support.base.reason is None and 'stale' in support.base.stop:
                x=make('reacquire_current_view',query.subject,query.predicate,None,'stale_view',
                       expected_version=current.generation,current_version=world.version)
                admit((x,));return finish('revision_required','stale_current_view',True)
            stale=[]
            for law in laws:
                for scope,pin in law.fit_versions:
                    meter.charge()
                    actual=world.scope_versions.get(scope,'')
                    if actual!=pin:
                        stale.append(make('law_revalidation',query.subject,query.predicate,None,'stale_law_pin',law=law.key,
                                          context=scope,scope_version=actual,expected_version=pin,current_version=actual))
            if stale:
                admit(stale);return finish('revision_required','stale_law_requires_authority',True)
            if proof is not None and proof.conflicts:
                idx=_Index(current,meter);items=[]
                for k in proof.conflicts:
                    receipts=idx.slot_receipts(k.subject,k.predicate,meter)
                    slot=idx.slots.get((k.subject,k.predicate))
                    actual_clash=slot is not None and slot.status=='conflict'
                    items.append(make('resolve_conflict' if actual_clash else 'review_competing_proofs',
                                      k.subject,k.predicate,None,
                                      'observed_conflict' if actual_clash else 'conditional_conflict',receipts))
                admit(items);return finish('revision_required','conflicting_current_evidence_or_laws',True)
            return finish('refused',support.reason)
        if support.status in ('hypothesis','budget_exhausted') or not support.complete:
            if proof is not None:
                items=[make('lookup_existing_slot',k.subject,k.predicate,None,'unresolved_slot')
                       for k in proof.unresolved]
                admit(items)
            return finish('unresolved','no_complete_support_assessment')
        if support.status=='unknown':
            return finish('unknown','no_qualified_derived_target',True)
        if support.status=='conditional_supported':return finish('no_obligation','all_values_conditionally_supported',True)
        if support.status not in ('conditional_inferred','conditional_dependent_match'):
            return finish('unresolved','unsupported_assessment_status')

        index=_Index(current,meter);cache={}
        def paths(law,blocked):
            meter.charge(1+len(blocked))
            key=law.key,tuple(sorted(blocked))
            if key in cache:return cache[key]
            out=_repair_paths(index,query.subject,law,blocked,meter)
            if len(cache)<MAX_REPAIR_CACHE:cache[key]=out
            return out

        for value in support.values:
            meter.charge()
            if value.status=='supported':continue
            obj=value.object;headkey=ClaimKey(query.subject,query.predicate,obj)
            head=index.groups.get(headkey,());meter.charge(len(head))
            current_head_groups={e.source for e in head}
            # Enumerate finite alternative laws and eligible existing head
            # groups. Candidate cost is exact distinct external observations
            # under the selected witness; a global minimum is only claimed
            # if every bounded candidate search completes.
            training_paths=[];chosen=None
            def choose(candidate):
                nonlocal chosen
                # A training-free head-only candidate is handled first.
                # Otherwise prefer existing observed head at equal cost.
                key=lambda x:(x[0],x[2]!='existing_head',x[1],x[3] or '')
                if chosen is None or key(candidate)<key(chosen):chosen=candidate
            for law in sorted(laws,key=lambda l:l.key):
                meter.charge(1+len(law.sources));training=frozenset(law.sources)
                path=paths(law,training).get(obj)
                if path is None:continue
                training_paths.append((law,path,training))
                candidate=(len(path.repairs)+1,law.key,'new_head',None,law,path,training)
                if not path.repairs:
                    # Complete prior unsupported assessment excludes a zero-
                    # observation solution. One independent head receipt is
                    # therefore globally optimal and avoids body revisions.
                    chosen=candidate;break
                choose(candidate)
            if chosen is None:
                return finish('unresolved','no_grounded_repair_candidate')
            if chosen[0]>1:
                # With no training-free path, its minimum repair cardinality
                # is a lower bound for any fixed existing head group (which
                # only forbids additional sources). Stop on that bound.
                lower=min(len(p.repairs) for _,p,_ in training_paths)
                optimal=False
                for law,path,training in training_paths:
                    if len(path.repairs)>chosen[0]:continue
                    for head_source in sorted(current_head_groups-training):
                        meter.charge()
                        blocked=training|{head_source}
                        p=paths(law,blocked).get(obj)
                        if p is not None:
                            choose((len(p.repairs),law.key,'existing_head',head_source,law,p,blocked))
                            if chosen[0]==lower:optimal=True;break
                    if optimal:break
            count,_,route,head_source,law,path,blocked=chosen
            if count==0:
                # A zero-repair existing independent head would contradict
                # the completed support assessment; fail closed.
                return finish('refused','support_plan_inconsistency')
            items=[];repair_ids=[]
            for key in sorted(path.repairs):
                uses=tuple(sorted({s.use for s in path.steps if s.key==key and s.blocked}))
                kind='guard_alternative' if 'guard' in uses else 'premise_alternative'
                x=make(kind,key.subject,key.predicate,key.object,'observed_shape_needs_external_source',
                       index.receipts(key,meter),blocked,law=law.key,uses=uses)
                items.append(x);repair_ids.append(x.id)
            if route=='new_head':
                # Kept actual sources are known; sources fulfilling repair
                # obligations are not. Represent those exclusions by IDs.
                kept={s.receipt.source for s in path.steps if not s.blocked}
                exclusions=set(law.sources)|kept|current_head_groups
                headkind='head_observation' if not head else 'independent_head_source'
                x=make(headkind,headkey.subject,headkey.predicate,headkey.object,
                       'conditional_inferred_target' if not head else 'observed_dependent_head',
                       index.receipts(headkey,meter),exclusions,
                       source_dependencies=repair_ids,depends=repair_ids,law=law.key)
                items.append(x)
            external_ids=tuple(x.id for x in items)
            revision_ids=[]
            for key in revalidate:
                # Do not silently update a fit pin when observations arrive.
                x=make('law_revalidation',query.subject,query.predicate,None,'prospective_scope_pin_change',
                       depends=external_ids,law=key,
                       expected_version=current.scope_version,current_version=current.scope_version)
                items.append(x);revision_ids.append(x.id)
            admit(items)
            plan_route=('head_source_only' if route=='new_head' and not path.repairs else
                        'repair_then_head' if route=='new_head' else 'repair_for_existing_head')
            plans.append(EvidencePlan(obj,value.status,plan_route,law.key,
                                      (*external_ids,*revision_ids),count,True,
                                      not bool(revalidate),bool(revalidate),head_source))
        return finish('obligations','conditional_external_evidence_needs',True)
    except (_Exhausted,_StateBound):
        # Preserve only fully constructed prior plans. Never mark a partial
        # repair search as minimal or sufficient, and never write knowledge.
        return finish('budget_exhausted','bounded_obligation_planning_limit')


def verify_obligation_result(world,view,query:Query,laws:tuple,expected:ObligationResult,**kwargs)->bool:
    """Independent current replay of a complete diagnostic plan receipt.

    This is newly metered work under the caller's explicit cap, not historical
    execution authentication or permission to write any planned observation.
    """
    if not isinstance(expected,ObligationResult) or not expected.complete:return False
    fresh=evidence_obligations(world,view,query,laws,**kwargs)
    return fresh.complete and fresh==expected
