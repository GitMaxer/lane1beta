"""External actual HKB requalification of finite hypothetical plan families.

Prior proposal IDs never identify actual source groups. An independently
qualified current observation census, current actual target proof, and any
explicitly reissued finite hypothetical completion are three different
result classes. Prior plan realization is only a comparison of its proposed
logical propositions with actual current observations, not proof, support,
truth, sufficient action, or authenticated external lineage.
"""
from collections import defaultdict
from dataclasses import dataclass
from .regular_hypothetical import (HypotheticalCompletion,Proposal,HypotheticalBudget,
    minimal_hypothetical_completion,verify_hypothetical_completion)
from .regular_recursive import certified_regular_read,RegularResult
from .recursive_reasoning import _Stop,_Refuse,RecursiveBudget
from .law_catalog import CatalogPin,CatalogBudget
from .proofs import Query,Receipt,MAX_WORK
from .hkb_direct import HKBReadBinding,_binding_current
from .extraction import _edge

@dataclass(frozen=True)
class ActualProposalValue:
    object:str
    receipts:tuple[Receipt,...]

@dataclass(frozen=True)
class ProposalObservation:
    proposal:Proposal
    owner:str
    generation:str
    context:str
    scope_version:str
    status:str # observed | absent | contradicted_functional | ambiguous_functional | stale_type
    actual_values:tuple[ActualProposalValue,...]
    # Matching actual rows, never a proposal ID interpreted as a source.
    matching_receipts:tuple[Receipt,...]
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class PlanRealization:
    proposal_ids:tuple[str,...]
    status:str # all_observed_not_proof | partially_observed | none_observed | blocked_observations
    observed:tuple[str,...]
    absent:tuple[str,...]
    contradicted:tuple[str,...]
    ambiguous:tuple[str,...]
    stale:tuple[str,...]
    hkb_support_qualified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class HypotheticalLifecycle:
    status:str
    reason:str
    old_pin:CatalogPin
    current_pin:CatalogPin
    query:Query
    target:str
    prior_receipt_current_rejected:bool
    catalog_changed:bool
    proposal_observations:tuple[ProposalObservation,...]
    prior_plan_realizations:tuple[PlanRealization,...]
    census_complete:bool
    current_goal_status:str
    current_goal_reason:str
    current_actual_proof:RegularResult|None
    current_goal_complete:bool
    reissue_requested:bool
    remaining_status:str
    remaining_completion:HypotheticalCompletion|None
    remaining_complete:bool
    work:int
    prior_verification_work:int
    stale_challenge_work:int
    observation_work:int
    observation_verification_work:int
    realization_work:int
    current_actual_work:int
    remaining_work:int
    actual_slot_lookups:int
    independent_slot_lookups:int
    complete:bool
    lineage_authenticated:bool=False
    empirical_law_authority:bool=False
    hkb_support_qualified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class LifecycleVerification:
    ok:bool
    reason:str
    work:int

class _Meter:
    def __init__(self,cap):self.cap=cap;self.work=0
    def charge(self,n=1):
        if n>self.cap-self.work:raise _Stop('lifecycle_work_limit')
        self.work+=n

def _same_type(old,w,p):
    before=old.schema.get(p.predicate);now=w.schema.get(p.predicate)
    return (before is not None and now is not None and
        (before.domain,before.target,before.functional)==(now.domain,now.target,now.functional)
        and old.entities.get(p.subject)==before.domain and old.entities.get(p.object)==before.target
        and w.entities.get(p.subject)==now.domain and w.entities.get(p.object)==now.target)

def _status(role,values,proposal):
    if role.functional and len(values)>1:return 'ambiguous_functional'
    if any(v.object==proposal.object for v in values):return 'observed'
    if role.functional and values:return 'contradicted_functional'
    return 'absent'

def _observations(old,w,pin,proposals,m,b,grouped):
    cache={};rows=lookups=0;out=[]
    for p in proposals:
        m.charge()
        if not _same_type(old,w,p):
            out.append(ProposalObservation(p,pin.owner,pin.generation,pin.context,pin.scope_version,'stale_type',(),()));continue
        k=p.subject,p.predicate;role=w.schema[p.predicate];m.charge()
        if grouped and k in cache:values=cache[k]
        else:
            m.charge(2);facts=w.lookup(pin.context,*k);lookups+=1
            if type(facts) is not tuple:raise _Refuse('invalid_current_proposal_slot')
            if len(facts)>b.max_rows-rows:raise _Stop('proposal_census_row_limit')
            m.charge(len(facts));rows+=len(facts);group={};last=None
            for f in facts:
                e=_edge(w,f,*k,pin.context,pin.scope_version,role)
                if last is not None and e.id<=last:raise _Refuse('noncanonical_current_slot')
                last=e.id;group.setdefault(e.object,[]).append(Receipt(e.id,e.source,e.version,e.scope_version))
            m.charge(len(group)*(1+len(group).bit_length()))
            values=tuple(ActualProposalValue(v,tuple(group[v])) for v in sorted(group))
            if grouped:cache[k]=values
        m.charge(len(values)+1)
        match=next((x.receipts for x in values if x.object==p.object),())
        out.append(ProposalObservation(p,pin.owner,pin.generation,pin.context,pin.scope_version,_status(role,values,p),values,match))
    return tuple(out),lookups

def _independent_observations(old,w,pin,proposals,observations,m,b):
    # Fresh direct actual lookup per unique current typed slot, independent
    # raw row-group canonicalization. Never trust observed classification.
    keys=set()
    for p in proposals:
        m.charge()
        if _same_type(old,w,p):keys.add((p.subject,p.predicate))
    m.charge(len(keys)*(1+len(keys).bit_length()));raw={};rows=0
    for u,p in sorted(keys):
        m.charge(2);role=w.schema[p];fs=w.lookup(pin.context,u,p)
        if type(fs) is not tuple:raise _Refuse('invalid_independent_current_slot')
        if len(fs)>b.max_rows-rows:raise _Stop('independent_census_row_limit')
        rows+=len(fs);m.charge(len(fs));groups={};last=None
        for f in fs:
            # Independent current actual-record and typing audit.
            if (f.scope,f.subject,f.role)!=(pin.context,u,p) or f.origin!='observation' or w.records.get(f.key)!=f or w.entities.get(f.obj)!=role.target:raise _Refuse('independent_actual_row_mismatch')
            if type(f.key) is not str or type(f.source) is not str or not f.key or not f.source or last is not None and f.key<=last:raise _Refuse('noncanonical_independent_current_row')
            last=f.key;groups.setdefault(f.obj,[]).append((f.key,f.source))
        m.charge(len(groups)*(1+len(groups).bit_length()))
        raw[u,p]=tuple(ActualProposalValue(v,tuple(Receipt(k,s,pin.generation,pin.scope_version) for k,s in sorted(rs))) for v,rs in sorted(groups.items()))
        m.charge(sum(len(x.receipts)*(1+len(x.receipts).bit_length()) for x in raw[u,p]))
    if type(observations) is not tuple or len(observations)!=len(proposals):raise _Refuse('incomplete_proposal_census')
    for p,o in zip(proposals,observations):
        m.charge()
        if type(o) is not ProposalObservation or o.proposal!=p or (o.owner,o.generation,o.context,o.scope_version)!=(pin.owner,pin.generation,pin.context,pin.scope_version) or o.execution_permitted is not False or o.write_permitted is not False:
            raise _Refuse('invalid_proposal_observation')
        if not _same_type(old,w,p):
            if (o.status,o.actual_values,o.matching_receipts)!=('stale_type',(),()):raise _Refuse('stale_proposal_misreported')
            continue
        vs=raw[p.subject,p.predicate];role=w.schema[p.predicate]
        m.charge(1+len(vs));match=tuple(r for v in vs if v.object==p.object for r in v.receipts)
        status='ambiguous_functional' if role.functional and len(vs)>1 else 'observed' if match else 'contradicted_functional' if role.functional and vs else 'absent'
        if (o.status,o.actual_values,o.matching_receipts)!=(status,vs,match):raise _Refuse('proposal_census_mismatch')
    return len(keys)

def _realizations(prior,obs,m):
    m.charge(len(obs));status={o.proposal.id:o.status for o in obs};out=[]
    for p in prior.plans:
        m.charge(1+len(p.proposal_ids));by=defaultdict(list)
        for k in p.proposal_ids:
            if k not in status:raise _Refuse('prior_plan_proposal_missing')
            by[status[k]].append(k)
        observed=tuple(by['observed']);absent=tuple(by['absent']);contradicted=tuple(by['contradicted_functional']);ambiguous=tuple(by['ambiguous_functional']);stale=tuple(by['stale_type'])
        s='blocked_observations' if contradicted or ambiguous or stale else 'all_observed_not_proof' if len(observed)==len(p.proposal_ids) else 'partially_observed' if observed else 'none_observed'
        out.append(PlanRealization(p.proposal_ids,s,observed,absent,contradicted,ambiguous,stale))
    return tuple(out)

def track_hypothetical_lifecycle(binding,old_world,old_pin,old_laws,prior,world,pin,laws,query,*,target,proposals,total_work_units,reissued_proposals=None,declared_universe=False,method=None,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),hypothetical_budget=HypotheticalBudget(),census_mode='grouped'):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or type(census_mode) is not str or census_mode not in ('grouped','per_proposal') or type(declared_universe) is not bool or method is not None and (type(method) is not str or method not in ('symbolic','exhaustive','branch')):
        raise ValueError('bounded explicit hypothetical lifecycle required')
    pre=_Meter(total_work_units);ov=sv=ow=iv=rw=cw=hw=0;phase='pre';m=pre;stale=False;changed=False
    requested=reissued_proposals is not None or declared_universe or method is not None
    goal='unqualified';goal_reason='';rs='not_requested' if not requested else 'unqualified';lookups=ind_lookups=0
    obs=real=();actual=remaining=None;census=goal_complete=remaining_complete=False
    def out(status,reason,*,complete=False,retain=False):
        result=HypotheticalLifecycle(status,reason,old_pin,pin,query,target,stale,changed,
            obs if retain else (),real if retain else (),census if retain else False,
            goal if retain else 'unqualified',goal_reason if retain else '',actual if retain else None,goal_complete if retain else False,
            requested,rs if retain else ('unqualified' if requested else 'not_requested'),remaining if retain else None,remaining_complete if retain else False,
            pre.work+ov+sv+ow+iv+rw+cw+hw,ov,sv,ow,iv,rw,cw,hw,
            lookups,ind_lookups,complete)
        assert result.work<=total_work_units
        return result
    rem=lambda:total_work_units-pre.work-ov-sv-ow-iv-rw-cw-hw
    try:
        pre.charge()
        if type(binding) is not HKBReadBinding or not _binding_current(binding) or type(old_world) is not binding.map_type or type(world) is not binding.map_type or type(old_pin) is not CatalogPin or type(pin) is not CatalogPin or type(prior) is not HypotheticalCompletion or type(query) is not Query or query.object is not None:
            raise _Refuse('actual_current_lifecycle_required')
        if type(proposals) is not tuple or len(proposals)>hypothetical_budget.max_proposals or not all(type(p) is Proposal for p in proposals):raise _Refuse('explicit_prior_proposal_tuple_required')
        pre.charge(2)
        if (old_pin.owner,old_pin.context,old_pin.source_sha256)!=(pin.owner,pin.context,pin.source_sha256):raise _Refuse('owner_context_or_binding_drift')
        if old_pin.generation!=old_world.version or pin.generation!=world.version or old_pin.scope_version!=old_world.scope_versions.get(old_pin.context,'') or pin.scope_version!=world.scope_versions.get(pin.context,''):raise _Refuse('stale_snapshot')
        if old_pin.generation==pin.generation:return out('unchanged_snapshot','no_distinct_actual_content_generation')
        changed=(old_pin.catalog_digest,old_pin.law_count)!=(pin.catalog_digest,pin.law_count)
        opts=dict(target=target,proposals=proposals,declared_universe=True,budget=budget,catalog_budget=catalog_budget,hypothetical_budget=hypothetical_budget)
        v=verify_hypothetical_completion(binding,old_world,old_pin,query,old_laws,prior,total_work_units=rem(),**opts);ov=v.work
        if not v.ok:return out('refused','prior_hypothetical_receipt:'+v.reason)
        challenge=verify_hypothetical_completion(binding,world,pin,query,laws,prior,total_work_units=rem(),**opts);sv=challenge.work
        if challenge.ok:return out('refused','prior_hypothetical_unexpectedly_current')
        if challenge.reason!='invalid_completion_result':return out('deferred','prior_stale_challenge:'+challenge.reason)
        stale=True
        phase='obs';m=_Meter(rem());obs,lookups=_observations(old_world,world,pin,proposals,m,hypothetical_budget,census_mode=='grouped');ow=m.work
        phase='ind';m=_Meter(rem());ind_lookups=_independent_observations(old_world,world,pin,proposals,obs,m,hypothetical_budget);iv=m.work;census=True
        phase='real';m=_Meter(rem());real=_realizations(prior,obs,m);rw=m.work
        # Current actual query proof: no hypothetical overlay involved.
        phase='target';m=_Meter(rem());m.charge()
        role=world.schema.get(query.predicate)
        if role is None or world.entities.get(target)!=role.target or world.entities.get(query.subject)!=role.domain:
            rw+=m.work;goal='stale_target_type';goal_reason='current_query_target_type_changed';return out('current_goal_refused',goal_reason,retain=True)
        rw+=m.work
        phase='current';r=certified_regular_read(binding,world,pin,query,laws,total_work_units=rem(),budget=budget,catalog_budget=catalog_budget);cw=r.work
        if not r.complete:
            goal_reason=r.reason
            if r.status not in ('refused','ineligible'):return out('deferred','current_goal:'+r.reason)
            goal='conflict_refused' if r.reason=='observed_functional_conflict' else 'stale_fit_refused' if r.reason=='stale_law' else 'refused'
            return out('current_goal_refused',r.reason,retain=True)
        phase='goal';m=_Meter(rem());m.charge(1+len(r.result.values))
        actual=r.result;goal_complete=True;goal_reason=r.reason
        v=next((x for x in actual.values if x.object==target),None)
        goal='unknown' if v is None else 'observed' if v.status=='observed' else 'conditional'
        rw+=m.work
        if not requested:
            rs='not_requested';return out('lifecycle_complete','actual_observation_census_and_current_proof_only',complete=True,retain=True)
        phase='reissue';m=_Meter(rem());m.charge(1+len(proposals))
        # Explicit reissue is a *new* caller declaration, not reuse of an old
        # mask, plan, source-group tag or law authority receipt.
        valid_reissue=(declared_universe and method is not None and type(reissued_proposals) is tuple and len(reissued_proposals)==len(proposals) and all(type(p) is Proposal and all(type(x) is str for x in (p.id,p.subject,p.predicate,p.object)) for p in reissued_proposals) and reissued_proposals==proposals and all(o.status!='stale_type' for o in obs))
        rw+=m.work
        if not valid_reissue:
            rs='reissue_refused';return out('reissue_refused','explicit_same_current_valid_finite_proposal_universe_required',retain=True)
        if goal!='unknown':
            rs='current_goal_present_no_hypotheses_needed';remaining_complete=True
            return out('lifecycle_complete','actual_current_goal_and_reissued_universe',complete=True,retain=True)
        phase='remaining';h=minimal_hypothetical_completion(binding,world,pin,query,laws,target=target,proposals=reissued_proposals,total_work_units=rem(),declared_universe=True,budget=budget,catalog_budget=catalog_budget,hypothetical_budget=hypothetical_budget,method=method);hw=h.work
        rs=h.status
        if not h.complete:
            if h.status in ('refused','ineligible'):return out('reissue_refused',h.reason,retain=True)
            return out('deferred','remaining_hypotheses:'+h.reason)
        remaining=h;remaining_complete=True
        return out('lifecycle_complete','actual_current_goal_and_fresh_finite_hypothetical_family',complete=True,retain=True)
    except _Stop as ex:
        if phase=='obs':ow=m.work
        elif phase=='ind':iv=m.work
        elif phase=='real':rw=m.work
        elif phase in ('target','goal','reissue'):rw+=m.work
        return out('deferred',str(ex))
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:
        if phase=='obs':ow=m.work
        elif phase=='ind':iv=m.work
        elif phase=='real':rw=m.work
        elif phase in ('target','goal','reissue'):rw+=m.work
        return out('refused',str(ex))

def verify_hypothetical_lifecycle(binding,old_world,old_pin,old_laws,prior,world,pin,laws,query,result,*,target,proposals,total_work_units,reissued_proposals=None,declared_universe=False,method=None,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),hypothetical_budget=HypotheticalBudget()):
    """Fresh complete per-proposal replay, including separately qualified
    census when current actual law/proof is refused. No old authority."""
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded lifecycle verification')
    m=_Meter(total_work_units)
    try:
        m.charge()
        if type(result) is not HypotheticalLifecycle or result.old_pin!=old_pin or result.current_pin!=pin or result.query!=query or result.target!=target or result.prior_receipt_current_rejected is not True or result.census_complete is not True or result.lineage_authenticated is not False or result.empirical_law_authority is not False or result.hkb_support_qualified is not False or result.execution_permitted is not False or result.write_permitted is not False:
            raise _Refuse('invalid_lifecycle_result')
        if type(result.proposal_observations) is not tuple or len(result.proposal_observations)!=len(proposals) or type(result.prior_plan_realizations) is not tuple or len(result.prior_plan_realizations)>hypothetical_budget.max_plans or type(result.complete) is not bool or type(result.current_goal_complete) is not bool or type(result.remaining_complete) is not bool or type(result.reissue_requested) is not bool or type(result.catalog_changed) is not bool:
            raise _Refuse('invalid_lifecycle_payload')
        if result.current_goal_complete!=(type(result.current_actual_proof) is RegularResult) or result.remaining_completion is not None and type(result.remaining_completion) is not HypotheticalCompletion:
            raise _Refuse('invalid_current_proof_or_hypothetical_family')
        def receipts(rs):
            if type(rs) is not tuple:raise _Refuse('invalid_actual_receipt_tuple')
            m.charge(len(rs))
            if not all(type(x) is Receipt and all(type(v) is str for v in (x.id,x.source,x.version,x.scope_version)) for x in rs):raise _Refuse('invalid_actual_source_receipt')
        for o in result.proposal_observations:
            m.charge()
            if type(o) is not ProposalObservation or type(o.proposal) is not Proposal or not all(type(x) is str for x in (o.proposal.id,o.proposal.subject,o.proposal.predicate,o.proposal.object,o.owner,o.generation,o.context,o.scope_version,o.status)) or type(o.actual_values) is not tuple or o.execution_permitted is not False or o.write_permitted is not False:
                raise _Refuse('invalid_proposal_observation_type')
            receipts(o.matching_receipts)
            for x in o.actual_values:
                m.charge()
                if type(x) is not ActualProposalValue or type(x.object) is not str:raise _Refuse('invalid_actual_proposal_value')
                receipts(x.receipts)
        for p in result.prior_plan_realizations:
            m.charge()
            if type(p) is not PlanRealization or type(p.status) is not str or p.hkb_support_qualified is not False or p.execution_permitted is not False or p.write_permitted is not False:raise _Refuse('invalid_plan_realization')
            for xs in (p.proposal_ids,p.observed,p.absent,p.contradicted,p.ambiguous,p.stale):
                if type(xs) is not tuple:raise _Refuse('invalid_realization_labels')
                m.charge(len(xs))
                if not all(type(x) is str for x in xs):raise _Refuse('invalid_realization_proposal_id')
        cold=track_hypothetical_lifecycle(binding,old_world,old_pin,old_laws,prior,world,pin,laws,query,target=target,proposals=proposals,total_work_units=total_work_units-m.work,reissued_proposals=reissued_proposals,declared_universe=declared_universe,method=method,budget=budget,catalog_budget=catalog_budget,hypothetical_budget=hypothetical_budget,census_mode='per_proposal')
        if not cold.census_complete:return LifecycleVerification(False,cold.reason,m.work+cold.work)
        # Work/lookup metrics intentionally differ; exact semantics and
        # actual current source/proof/remaining hypothetical receipts match.
        fields=('status','reason','catalog_changed','proposal_observations','prior_plan_realizations','census_complete','current_goal_status','current_goal_reason','current_actual_proof','current_goal_complete','reissue_requested','remaining_status','remaining_completion','remaining_complete','complete')
        ok=all(getattr(cold,k)==getattr(result,k) for k in fields)
        return LifecycleVerification(ok,('independent_current_lifecycle_replay' if cold.complete else 'independent_observation_census_and_current_refusal_replay') if ok else 'lifecycle_replay_mismatch',m.work+cold.work)
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return LifecycleVerification(False,str(ex),m.work)
