"""Same-call qualified source closure reuse for explicit evidence stages.

Only actual fully independently qualified source diagnostic retained in this
call. No external base/result/boolean, no partial source or fabricated future
evidence. Each final frontier performs fresh current witness validation and
independent entire repair frontier certification. Unknown path remains actual fresh stage qualification, no reused
unqualified source across offers. No external action/write.
"""
from dataclasses import dataclass,replace
try:
    from .law_catalog import CatalogPin,CatalogBudget,MAX_WORK,issue_law_catalog,verify_selection_scan
    from .hkb_direct import HKBReadBinding,_binding_current
    from .proofs import Query
    from .nested_reasoning import NestedBudget,verify_nested_witnesses,nested_reason
    from .extraction import ExtractionBudget
    from .nested_source_independence import IndependenceBudget,verify_source_witnesses,_text
    from .nested_source_fused import FusedSourceQualification,qualify_nested_sources_once
    from .nested_evidence_obligations import (ObligationBudget,NestedEvidenceObligations,MissingSlotQuestion,plan_nested_evidence,_RepairIndex,_routes,_verify_plans,_pin_ok,_Meter,_Limit,_Invalid)
    from .nested_evidence_frontier_verify import verify_evidence_frontier
except ImportError:
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import CatalogPin,CatalogBudget,MAX_WORK,issue_law_catalog,verify_selection_scan
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import HKBReadBinding,_binding_current
    from experiments.knowledge_core_unification.goa_yellow.proofs import Query
    from experiments.knowledge_core_unification.goa_yellow.nested_reasoning import NestedBudget,verify_nested_witnesses,nested_reason
    from experiments.knowledge_core_unification.goa_yellow.extraction import ExtractionBudget
    from experiments.knowledge_core_unification.goa_yellow.nested_source_independence import IndependenceBudget,verify_source_witnesses,_text
    from experiments.knowledge_core_unification.goa_yellow.nested_source_fused import FusedSourceQualification,qualify_nested_sources_once
    from experiments.knowledge_core_unification.goa_yellow.nested_evidence_obligations import (ObligationBudget,NestedEvidenceObligations,MissingSlotQuestion,plan_nested_evidence,_RepairIndex,_routes,_verify_plans,_pin_ok,_Meter,_Limit,_Invalid)
    from experiments.knowledge_core_unification.goa_yellow.nested_evidence_frontier_verify import verify_evidence_frontier

@dataclass(frozen=True)
class EvidenceOffer:
    kind:str # explicit source diagnostic or complete evidence frontier
    budget:int
    def __post_init__(self):
        if self.kind not in ('source','frontier') or type(self.budget) is not int or not 0<=self.budget<=MAX_WORK:raise ValueError('explicit bounded evidence stage required')

@dataclass(frozen=True)
class EvidenceStage:
    kind:str
    status:str
    reason:str
    source:object|None # only explicitly requested source diagnostic
    frontier:object|None # only independently qualified frontier/questions
    qualified:bool
    work:int
    catalog_work:int
    source_work:int
    frontier_work:int
    reused_source:bool
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False

@dataclass(frozen=True)
class EvidenceSequence:
    status:str
    reason:str
    stages:tuple[EvidenceStage,...]
    best_frontier:int|None
    source_stage:int|None
    budget:int
    work_units:int
    final_current_pin_verified:bool
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False

_ISSUER=object()
def _failed_status(reason):return 'deferred' if any(x in reason for x in ('limit','budget','exhaust','deferred')) else 'refused'

def _frontier(issuer,binding,world,query,catalog,pin,laws,source,cap,*,mode,caller_exclusions,pairwise_distinct_leaves,verification_budget,independence_budget,obligation_budget):
    if issuer is not _ISSUER or type(source) is not FusedSourceQualification or not source.final_current_pin_verified or not source.complete_negative_diagnostics or source.diagnostic is None:raise ValueError('private same-call fully qualified source required')
    pw=vw=fw=iw=0;stats=[0,0,0];m=v=None;verified=False
    def finish(status,why,routes=(),nodes=(),ok=False):
        r=NestedEvidenceObligations(status,why,source,routes,nodes,(),caller_exclusions,pairwise_distinct_leaves,mode,0,pw,vw,fw,*stats,ok,frontier_verification_work=iw,frontier_independently_verified=verified)
        if r.work_units>cap:raise AssertionError('samecall frontier cap exceeded')
        return r
    try:
        local=source.base.read.nested;selected=source.base.read.selection
        if not _pin_ok(binding,catalog,world,pin,query,selected,local) or source.diagnostic.caller_exclusions!=caller_exclusions or source.diagnostic.pairwise_distinct_leaves!=pairwise_distinct_leaves:raise _Invalid('foreign_current_source_or_policy')
        fee=2+sum(3+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None) for d in selected.declarations)+len(selected.dependency_roles);final_fee=10+fee
        if final_fee+fee>cap:return finish('deferred','final_pin_and_materialization_reserve')
        remaining=cap-final_fee;m=_Meter(remaining);m.charge(fee);admitted=selected.materialize(binding);pw=m.work;m=None
        # Fresh actual current slot/proof DAG validation. Source table's
        # completeness already independently qualified in same immutable Map;
        # do not accept previous base/witness from an external caller.
        check=verify_nested_witnesses(world,local,admitted,owner=pin.owner,verification_budget=replace(verification_budget,max_work_units=min(verification_budget.max_work_units,remaining-pw)));vw+=check.work
        if not check.ok:return finish(_failed_status(check.reason),'current_source_base_witness:'+check.reason)
        d=source.diagnostic
        check2=verify_source_witnesses(local.view,admitted,local,d.candidates,d.nodes,caller_exclusions,pairwise_distinct_leaves,independence_budget,remaining-pw-vw);vw+=check2.work_units
        if not check2.ok:return finish(_failed_status(check2.reason),'current_source_positive_witness:'+check2.reason)
        m=_Meter(remaining-pw-vw);index=_RepairIndex(local,admitted,caller_exclusions,obligation_budget,m);routes,nodes,stats=_routes(index,d,mode,pairwise_distinct_leaves);pw+=m.work;m=None
        v=_Meter(remaining-pw-vw);_verify_plans(local,admitted,d,routes,nodes,caller_exclusions,pairwise_distinct_leaves,obligation_budget,v);vw+=v.work;v=None
        cert=verify_evidence_frontier(local,admitted,d,routes,caller_exclusions,pairwise_distinct_leaves,obligation_budget,remaining-pw-vw,mode='auto');iw=cert.work_units
        if not cert.ok:return finish(_failed_status(cert.reason),'independent_frontier:'+cert.reason)
        verified=True;fw=final_fee
        if not _pin_ok(binding,catalog,world,pin,query,selected,local):return finish('refused','final_current_pin_mismatch')
        return finish('obligation_frontier_complete','same_current_source_full_independent_frontier',routes,nodes,True)
    except _Limit as e:
        if m is not None:pw+=m.work
        if v is not None:vw+=v.work
        return finish('deferred',str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        if m is not None:pw+=m.work
        if v is not None:vw+=v.work
        return finish('refused',str(e))


def _unknown_current(issuer,binding,world,query,catalog,pin,laws,source,cap,*,mode,caller_exclusions,pairwise_distinct_leaves,catalog_budget,nested_budget,verification_budget,obligation_budget):
    """Exactly current-stage unknown qualification; never cached source.

    This is the ordinary original independent unknown path on a just-created
    local candidate, not reusing an unqualified base across offers.
    """
    if issuer is not _ISSUER:raise ValueError('private current-stage unknown only')
    pw=vw=fw=0;m=None
    def finish(status,why,questions=(),ok=False):
        r=NestedEvidenceObligations(status,why,source,(),(),questions,caller_exclusions,pairwise_distinct_leaves,mode,0,pw,vw,fw,0,0,0,ok)
        if r.work_units>cap:raise AssertionError('unknown question cap')
        return r
    try:
        local=source.base.read.nested;selected=source.base.read.selection
        if local.status!='unknown' or not local.complete or local.unresolved or not selected.complete or local.conflicts:return finish('unqualified','not_complete_current_unknown')
        fee=2+sum(3+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None) for d in selected.declarations)+len(selected.dependency_roles);final_fee=10+fee
        if final_fee>cap:return finish('deferred','final_pin_reserve')
        remaining=cap-final_fee
        check=verify_selection_scan(binding,world,laws,pin,selected,expected_predicate=query.predicate,budget=replace(catalog_budget,max_work_units=min(catalog_budget.max_work_units,remaining)));pw+=check.work_units;remaining-=check.work_units
        if not check.ok:return finish(_failed_status(check.reason),'unknown_selection:'+check.reason)
        if fee>remaining:return finish('deferred','unknown_materialization_limit')
        pw+=fee;remaining-=fee;admitted=selected.materialize(binding)
        witness=verify_nested_witnesses(world,local,admitted,owner=pin.owner,verification_budget=replace(verification_budget,max_work_units=min(verification_budget.max_work_units,remaining)));vw+=witness.work;remaining-=witness.work
        if not witness.ok:return finish(_failed_status(witness.reason),'unknown_witness:'+witness.reason)
        replay=nested_reason(world,query,admitted,owner=pin.owner,context=pin.context,expected_generation=pin.generation,expected_scope_version=pin.scope_version,expected_law_digest=selected.law_digest,selection_digest=selected.selection_digest,budget=replace(nested_budget,max_work_units=min(nested_budget.max_work_units,remaining)),shared_prefix=True);vw+=replay.work;remaining-=replay.work
        if replay!=local or replay.certificate!=local.certificate:return finish('deferred' if replay.status=='budget_exhausted' else 'refused','unknown_replay_mismatch')
        m=_Meter(remaining);questions=[]
        for slot in local.view.slots:
            m.charge()
            if slot.status!='missing':continue
            if len(questions)>=obligation_budget.max_questions:raise _Limit('missing_question_output_limit')
            m.charge(2);role=world.schema[slot.predicate]
            if world.entities.get(slot.subject)!=role.domain or world.lookup(pin.context,slot.subject,slot.predicate)!=():raise _Invalid('current_missing_question_slot_mismatch')
            questions.append(MissingSlotQuestion(slot.subject,slot.predicate,role.domain,role.target,pin.owner,pin.generation,pin.context,pin.scope_version))
        questions=m.canonical(questions,key=lambda x:(x.subject,x.predicate));pw+=m.work;m=None;fw=final_fee
        if not _pin_ok(binding,catalog,world,pin,query,selected,local):return finish('refused','final_current_pin_mismatch')
        return finish('unknown_questions_only','complete_current_unknown_no_value_hypotheses',questions,True)
    except _Limit as e:
        if m is not None:pw+=m.work
        return finish('deferred',str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
        if m is not None:pw+=m.work
        return finish('refused',str(e))

def plan_evidence_sequence(binding,world,query,*,pin,laws,offers,total_work_units,caller_exclusions=(),pairwise_distinct_leaves=False,mode='projected_shared_frontier',catalog_budget=CatalogBudget(),nested_budget=NestedBudget(),verification_budget=ExtractionBudget(max_work_units=100000,max_seeds=1,max_roles=128,max_role_checks=4096,max_lookups=4096,max_rows=4096,max_edges=4096,max_nodes=2048),independence_budget=IndependenceBudget(),obligation_budget=ObligationBudget()):
    if type(pin) is not CatalogPin or type(laws) is not tuple or type(query) is not Query or query.object is not None or type(offers) is not tuple or not 1<=len(offers)<=8 or any(type(x) is not EvidenceOffer for x in offers) or type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or mode not in ('shared_frontier','repeated_frontier','projected_shared_frontier','projected_repeated_frontier') or type(pairwise_distinct_leaves) is not bool or pairwise_distinct_leaves and mode.startswith('projected') or type(caller_exclusions) is not tuple or len(caller_exclusions)>obligation_budget.max_groups or not all(_text(x) for x in caller_exclusions) or len(set(caller_exclusions))!=len(caller_exclusions):raise ValueError('explicit authorized bounded current evidence sequence required')
    catalog=None;source=None;stages=[];work=0;best=None;source_stage=None
    def current():return type(binding) is HKBReadBinding and _binding_current(binding) and type(world) is binding.map_type and world.version==pin.generation and world.scope_versions.get(pin.context,'')==pin.scope_version
    def finish(status,why,ok):
        nonlocal best,source_stage
        if work>total_work_units:raise AssertionError('pooled evidence sequence cap')
        if not ok:best=source_stage=None;out=tuple(replace(s,source=None,frontier=None,qualified=False) for s in stages)
        else:out=tuple(stages)
        return EvidenceSequence(status,why,out,best,source_stage,total_work_units,work,ok and (best is not None or source_stage is not None))
    if not current():return finish('refused','foreign_or_stale_snapshot',False)
    for offer in offers:
        grant=min(offer.budget,total_work_units-work);cw=sw=fw=0;outsource=outfrontier=None;qualified=False;status='deferred';why='budget';reused=source is not None
        if grant<=0:
            stages.append(EvidenceStage(offer.kind,status,why,None,None,False,0,0,0,0,reused));continue
        if catalog is None:
            issued=issue_law_catalog(binding,world,laws,pin,replace(catalog_budget,max_work_units=min(catalog_budget.max_work_units,grant)));cw=issued.work_units
            if issued.catalog is None:
                status=issued.status;why=issued.reason;work+=cw;stages.append(EvidenceStage(offer.kind,status,why,None,None,False,cw,cw,0,0,reused))
                if status=='refused':return finish('refused',why,False)
                continue
            catalog=issued.catalog
        if source is None:
            s=qualify_nested_sources_once(world,query,binding=binding,catalog=catalog,pin=pin,laws=laws,total_work_units=grant-cw,catalog_budget=catalog_budget,nested_budget=nested_budget,verification_budget=verification_budget,independence_budget=independence_budget,caller_exclusions=caller_exclusions,pairwise_distinct_leaves=pairwise_distinct_leaves);sw=s.work_units
            if s.final_current_pin_verified and s.complete_negative_diagnostics and s.diagnostic is not None:source=s
            else:
                local=s.base.read.nested if s.base is not None and s.base.read is not None else None
                if s.status=='refused' or local is not None and (local.conflicts or local.stale_laws or local.status=='refused'):
                    work+=cw+sw;stages.append(EvidenceStage(offer.kind,'refused',s.reason,None,None,False,cw+sw,cw,sw,0,False));return finish('refused',s.reason,False)
                # Explicit unknown frontier uses ordinary independent current-stage
                # selection/witness/replay; no partial source reused across offers.
                if offer.kind=='frontier' and local is not None and local.status=='unknown' and local.complete and not local.unresolved:
                    r=_unknown_current(_ISSUER,binding,world,query,catalog,pin,laws,s,grant-cw-sw,mode=mode,caller_exclusions=caller_exclusions,pairwise_distinct_leaves=pairwise_distinct_leaves,catalog_budget=catalog_budget,nested_budget=nested_budget,verification_budget=verification_budget,obligation_budget=obligation_budget);fw=r.work_units
                    status,why=r.status,r.reason;qualified=bool(r.complete_frontier and r.status=='unknown_questions_only');outfrontier=r if qualified else None
                else:status,why='deferred',s.reason
                used=cw+sw+fw;work+=used;stages.append(EvidenceStage(offer.kind,status,why,None,outfrontier,qualified,used,cw,sw,fw,False))
                if status=='refused':return finish('refused',why,False)
                if qualified:best=len(stages)-1;break
                continue
        if offer.kind=='source':
            # Explicit source intermediate is conditional compatibility only,
            # not evidence plans or source support. Charge final current pin.
            if grant-cw-sw>=4 and current():fw=4;status,why='source_diagnostic_complete','actual_current_independent_source_diagnostic';outsource=source;qualified=True
            else:status,why='deferred','source_stage_final_pin_budget'
        else:
            r=_frontier(_ISSUER,binding,world,query,catalog,pin,laws,source,grant-cw-sw,mode=mode,caller_exclusions=caller_exclusions,pairwise_distinct_leaves=pairwise_distinct_leaves,verification_budget=verification_budget,independence_budget=independence_budget,obligation_budget=obligation_budget);fw=r.work_units
            status,why=r.status,r.reason;qualified=bool(r.complete_frontier and r.frontier_independently_verified);outfrontier=r if qualified else None
        used=cw+sw+fw;work+=used
        if used>grant or work>total_work_units:raise AssertionError('pooled evidence sequence cap')
        if not current():status,why='refused','final_current_pin_mismatch';qualified=False;outsource=outfrontier=None
        stages.append(EvidenceStage(offer.kind,status,why,outsource,outfrontier,qualified,used,cw,sw,fw,reused))
        if status=='refused':return finish('refused',why,False)
        if qualified:
            if offer.kind=='source':source_stage=len(stages)-1
            else:best=len(stages)-1;break
    if not current():return finish('refused','final_current_pin_mismatch',False)
    return finish('qualified_sequence' if best is not None or source_stage is not None else 'unqualified_sequence','same_current_evidence_sequence',True)
