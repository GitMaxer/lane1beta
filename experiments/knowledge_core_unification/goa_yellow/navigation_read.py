"""Bounded 64D navigation -> typed HKB alternatives, never identity proof.

The external NavigationBatch is an owner-scoped candidate ordering signal.
Its geometric scores are not observations or evidence of source identity.
Only exact current HKB slot closures can support returned per-candidate facts;
conflicting slots remain conflicts, including when a source filter is given.
"""
from dataclasses import dataclass
from .extraction import (GraphRequest, NavigationBatch, ExtractionBudget, EdgeRef,
                         extract_view,verify_current_view,StaleSnapshot)


@dataclass(frozen=True)
class NavigationIntent:
    request: GraphRequest
    source_group: str|None=None
    object: str|None=None
    max_candidates: int=64
    max_seeds: int=8

    def __post_init__(self):
        q=self.request
        if (not isinstance(q,GraphRequest) or q.subjects or not q.cue or q.depth!=1 or len(q.roles)!=1):
            raise ValueError('single directed role and existing 64D cue required')
        if any(x is not None and (type(x) is not str or not x.strip()) for x in (self.source_group,self.object)):
            raise ValueError('invalid source or object constraint')
        if type(self.max_candidates) is not int or not 1<=self.max_candidates<=256:
            raise ValueError('bounded candidate count required')
        if type(self.max_seeds) is not int or not 1<=self.max_seeds<=16:
            raise ValueError('bounded selected alternatives required')


@dataclass(frozen=True)
class CandidateEvidence:
    subject:str
    zone:int
    score:float
    status:str
    reason:str
    values:tuple[str,...]
    observations:tuple[EdgeRef,...]
    selected_source_ids:tuple[str,...]
    # The slot may be current and independently closed, but the submitted
    # cue has not been proven to denote this entity/source.
    identity_verified:bool=False


@dataclass(frozen=True)
class NavigationRead:
    owner:str
    generation:str
    context:str
    budget:int
    status:str
    reason:str
    alternatives:tuple[CandidateEvidence,...]
    selected_batch_complete:bool
    extraction_work:int
    verification_work:int
    interpretation_work:int
    view_digest:str|None=None
    invariant_values:tuple[str,...]=()
    identity_verified:bool=False
    execution_permitted:bool=False

    @property
    def work_units(self):return self.extraction_work+self.verification_work+self.interpretation_work


def _shape(cap,intent):
    return ExtractionBudget(max_work_units=cap,max_candidates=intent.max_candidates,
        max_seeds=intent.max_seeds,max_roles=1,max_role_checks=cap,
        max_lookups=cap,max_rows=cap,max_edges=min(256,cap),max_nodes=min(128,cap+1))


def read_navigation(world,intent:NavigationIntent,navigation:NavigationBatch,*,budget:int):
    if not isinstance(intent,NavigationIntent) or not isinstance(navigation,NavigationBatch):
        raise ValueError('navigation intent and owner batch required')
    if type(budget) is not int or budget<0:raise ValueError('nonnegative work cap required')
    q=intent.request;owner,generation,context=q.owner,q.generation,q.context
    ew=vw=iw=0;view=None
    def finish(status,reason,alts=(),invariant=()):
        if ew+vw+iw>budget:raise AssertionError('navigation work cap exceeded')
        if world.version!=generation:
            status,reason,alts,invariant='refused','snapshot_changed',(),()
        return NavigationRead(owner,generation,context,budget,status,reason,tuple(alts),
              bool(view is not None and view.complete),ew,vw,iw,
              view.view_digest if view is not None else None,tuple(invariant))
    if generation!=world.version:return finish('refused','stale_generation')
    if budget<3:return finish('unresolved','work_budget')
    # Explicit read-only navigation + head-slot extraction. No global entity
    # scan and no creation of geometry. Unused extraction allowance flows to
    # independent verification and interpretation.
    eb=_shape(budget*2//3,intent)
    try:view=extract_view(world,q,eb,owner=owner,navigation=navigation)
    except StaleSnapshot:return finish('refused','stale_navigation')
    ew=view.cost.work_units
    rem=budget-ew
    v=verify_current_view(world,view,_shape(rem,intent),owner=owner)
    vw=v.work_units
    if not v.ok:return finish('refused_or_unresolved','current_view:'+v.reason)
    # Process only already bounded/reverified slots; meter every association.
    need=len(view.edges)+len(view.slots)+len(view.seeds)
    if need>budget-ew-vw:return finish('unresolved','interpretation_budget')
    iw=need
    rows={e.id:e for e in view.edges}
    slots={(s.subject,s.predicate):s for s in view.slots}
    out=[]
    for hit in view.seeds:
        s=slots.get((hit.subject,q.roles[0]))
        evidence=tuple(rows[i] for i in s.edge_ids) if s else ()
        matching=tuple(e for e in evidence if intent.source_group is None or e.source==intent.source_group)
        subset=tuple(e for e in matching if intent.object is None or e.object==intent.object)
        values=tuple(sorted({e.object for e in subset}))
        if s is None or s.status=='truncated':status,why='unresolved','slot_not_closed'
        elif s.status=='conflict':status,why='conflict','functional_clash'
        elif s.status=='missing':status,why='unresolved','open_world_missing'
        elif not matching:status,why='unresolved','requested_source_not_observed'
        elif not subset:status,why='unresolved','requested_object_not_observed'
        else:status,why='observed_alternative','current_closed_slot'
        # Conflicts and missing slots never report a unique resolved value.
        if status!='observed_alternative':values=()
        out.append(CandidateEvidence(hit.subject,hit.zone,hit.score,status,why,values,evidence,
                                     tuple(e.id for e in matching)))
    if not out:return finish('unresolved','no_qualified_navigation_candidates')
    if not view.complete:return finish('alternatives_incomplete','bounded_candidate_or_slot_truncation',out)
    if any(x.status!='observed_alternative' for x in out):
        return finish('ambiguous_or_unresolved','at_least_one_candidate_not_resolved',out)
    if len(out)==1:return finish('single_candidate_alternative','navigation_not_identity',out)
    first=out[0].values
    if all(x.values==first for x in out):
        # Invariant over only the passed/selected batch, not all HKB or actual
        # intended entity. No answer/fact promotion despite agreement.
        return finish('invariant_over_selected','navigation_identity_remains_unknown',out,first)
    return finish('ambiguous','distinct_current_alternative_values',out)
