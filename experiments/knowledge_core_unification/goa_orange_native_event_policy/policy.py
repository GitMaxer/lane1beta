"""N15 detached pre-commit counterfactual ranking, no actual event admission.

Reuses N14 exact independent-frame/lane verification. The only candidate
filter is source-fallback lane identity + actual native eligibility. The stock
ordering among surviving events is unchanged. No Event object or executable
lease is returned; never change, replace or retroactively rebind a stock
acquisition. All observed doses are zero, not source-specific causal evidence.
"""
from dataclasses import dataclass,field
from ziwago.memory.native_knowledge_port import Session
from experiments.knowledge_core_unification.goa_orange_native_physical_provenance.audit import audit_session,audit_role_windows,require
from experiments.knowledge_core_unification.goa_orange_native_transport_receipt.receipt import external


@dataclass(frozen=True)
class CounterfactualAdmission:
    status:str
    input_carrier_sha:str|None=None
    input_proof_sha:str|None=None
    stock_event:str|None=None
    counterfactual_event:str|None=None
    stock_lane_record:str|None=None
    counterfactual_lane_record:str|None=None
    eligible_events:int=0
    source_consistent_eligible:int=0
    excluded_eligible:int=0
    observed_event_rows:int=0
    stock_tick:int|None=None
    counterfactual_tick:int|None=None
    stock_mesh_tags:int|None=None
    counterfactual_mesh_tags:int|None=None
    stock_dose:float|None=None
    counterfactual_dose:float|None=None
    observed_source_event_keys:tuple=()
    actual_admission_performed:bool=field(default=False,init=False)
    semantic_witness:bool=field(default=False,init=False)
    joined_authority:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)


def compare_source_admission(session,raw_frames,memory,qualified):
    """Counterfactual source-lane eligibility, before unchanged stock commit.

    Caller explicitly supplied this input packet to actual session (witness
    does so via stock carrier). Current packet+geometry is rechecked, but
    equality cannot establish historic external authority or factual witness.
    Caller serializes owners; no global transaction/authentication claim.
    """
    require(type(session)is Session,'actual stock full-page session required')
    h,ext=external(memory,qualified,session.core.layout)
    require(h.fingerprint==session.source.fingerprint,'explicit packet differs from planned input carrier')
    before=session.core.fingerprint();audit=audit_session(session,raw_frames)
    eligible=tuple(x for x in audit['observations']if x.stock_eligible)
    candidates=tuple(x for x in eligible if x.source_lane_consistent and x.observed_lane_record=='source')
    # Exactly stock rank ordering; no dose/score/geometry preference introduced.
    rank=lambda x:(x.tick,x.event_mesh_tags,-x.zone)
    best=max(candidates,key=rank)if candidates else None
    stock=next((x for x in audit['observations']if x.event_key==audit['selected_event']),None)
    # Never substitute a later actual Event or issue a retrospective authority.
    status='refused_no_source_consistent_eligible_event'if best is None else 'counterfactual_same_as_stock'if stock is not None and best.event_key==stock.event_key else 'counterfactual_different_before_commit_only'
    h2,ext2=external(memory,qualified,session.core.layout)
    require(ext2==ext and h2.fingerprint==h.fingerprint and session.core.fingerprint()==before,'authority changed during diagnostic')
    result=CounterfactualAdmission(status,ext.carrier_sha,ext.source_proof,stock.event_key if stock else None,best.event_key if best else None,stock.observed_lane_record if stock else None,best.observed_lane_record if best else None,len(eligible),len(candidates),len(eligible)-len(candidates),len(audit['observations']),stock.tick if stock else None,best.tick if best else None,stock.event_mesh_tags if stock else None,best.event_mesh_tags if best else None,stock.dose if stock else None,best.dose if best else None,tuple(x.event_key for x in sorted(candidates,key=rank,reverse=True)))
    return result


def refuse_role_window_admission(view,lease,windows,raw_frames):
    """The public role-window interface exports no Session Event authority."""
    info=audit_role_windows(view,lease,windows,raw_frames)
    require(not info['event_authority'],'unexpected Event export')
    return CounterfactualAdmission('refused_no_exported_event_authority',input_carrier_sha=info['planned_carrier'],observed_event_rows=0)
