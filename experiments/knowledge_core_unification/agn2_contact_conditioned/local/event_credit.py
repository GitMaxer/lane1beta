"""Conservative opt-in event-confirmation admission for local AGD credit.
No external labels, no native hooks/threshold changes. This policy consumes
already independently verified paired receipts, not an authority over
arbitrary Python arrays. A positive permit must be tied to the same owner
parameter digest, operation, and previous completed tick; no future leakage.
"""
from dataclasses import dataclass
import hashlib,json

@dataclass(frozen=True)
class PairedEvidence:
    seed:int
    pair_id:str
    operating_point:str
    observed_tick:int
    provenance_sha:str
    same_initial_owner:bool
    same_base_cue:bool
    same_route_and_clock:bool
    actual_contact_dose_matched:bool
    matched_activity_counts:bool
    candidate_identity_diff:int
    flat_identity_diff:int
    shuffled_identity_diff:int|None
    old_protected_exact:bool
    source_disjoint:bool
    candidate_parameter_digest:str

@dataclass(frozen=True)
class Admission:
    qualified:bool
    reason:str
    evidence_sha:str
    seeds:int
    positive_pairs:int
    candidate_parameter_digest:str|None
    latest_observed_tick:int
    operation:str

def admit(records,*,operation,target_digest=None):
    """Strict promotion gate for a prequalified local candidate.
    Caller must verify measured origin, not merely assert Boolean values.
    Requires two independent seeds, complete controls, paired identity effect
    not just excitation and protected old response retention.
    """
    v=tuple(records)
    if not v:return Admission(False,'no physical evidence','',0,0,None,-1,operation)
    if any(type(r) is not PairedEvidence for r in v):raise TypeError('verified evidence rows required')
    if len({(r.seed,r.pair_id,r.operating_point) for r in v})!=len(v):raise ValueError('duplicate evidence')
    fp=hashlib.sha256(json.dumps([r.__dict__ for r in v],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    seeds=len({r.seed for r in v});digests={r.candidate_parameter_digest for r in v};d=(target_digest if target_digest in digests else None) if target_digest is not None else (next(iter(digests)) if len(digests)==1 else None);latest=max((r.observed_tick for r in v if r.candidate_parameter_digest==d),default=-1)
    # An empirical failure has priority: no spike-identity advantage anywhere.
    positive=[r for r in v if r.candidate_identity_diff>max(r.flat_identity_diff,r.shuffled_identity_diff if r.shuffled_identity_diff is not None else -1)]
    def out(ok,reason):return Admission(ok,reason,fp,seeds,len(positive),d,latest,operation)
    if not positive:return out(False,'no matched event superiority')
    if seeds<2 or {r.seed for r in positive}!={r.seed for r in v}:return out(False,'not confirmed independently')
    if not d:return out(False,'target parameter identity not qualified')
    if any(r.shuffled_identity_diff is None for r in v):return out(False,'missing matched shuffled control')
    if any(r.candidate_identity_diff<max(r.flat_identity_diff,r.shuffled_identity_diff) for r in v):return out(False,'held pair regression')
    if any(not (r.same_initial_owner and r.same_base_cue and r.same_route_and_clock and r.actual_contact_dose_matched and r.matched_activity_counts and r.old_protected_exact and r.source_disjoint) for r in v):return out(False,'missing causal/retention guard')
    if any(r.observed_tick<0 or min(r.candidate_identity_diff,r.flat_identity_diff,r.shuffled_identity_diff)<0 for r in v):raise ValueError('invalid evidence')
    return out(True,'event qualified component evidence')

def settle(controller,receipt,*,current_tick,admission,operation,confidence=1.):
    """Use AGD own receipt ownership, chemical gate, trust/expiry. No default.
    A permit is only based on earlier completed events and current parameter
    digest; no future observation or stale candidate is allowed to authorize.
    """
    ok=(type(admission) is Admission and admission.qualified and admission.operation==operation and admission.candidate_parameter_digest==controller.digest and admission.latest_observed_tick<receipt.tick_id<=current_tick)
    before=controller.digest;result=controller.settle(receipt,current_tick=current_tick,confirmed=ok,local=True,confidence=confidence)
    if not ok and controller.digest!=before:raise RuntimeError('unconfirmed write')
    return result

def review_current(panels):
    """Descriptive conservative assessment of actual AGN2 independent receipts.
    No positive sham/retention proof available here; do not fabricate one.
    """
    rows=[]
    for p in panels:
        for r in p['role_pairs']:
            cand=r['arms']['typed'];control=r['arms']['flat'];c=cand['counts'];f=control['counts'];slots=c['common_slots'];matched=c['positive_matched']==slots and c['unmatched_slots']==0 and f['positive_matched']==f['common_slots'] and f['unmatched_slots']==0
            # Compare actual role-swap identity differences, not counts/score.
            rows.append(PairedEvidence(p['seed'],str(r['pair']),str(p['c_m']),p['actual_ticks'],p['source_hmt_sha'],p['stock_disabled_exact']==len(p['cases']),bool(cand['same_sensory'] and control['same_sensory']),c['route_equal_steps']==c['assigned_steps'] and f['route_equal_steps']==f['assigned_steps'],matched,False,int(c['whole_spike_changed']),int(f['whole_spike_changed']),None,False,False,p['native_weight_sha']))
    decision=admit(rows,operation='typed_role_contact_experimental')
    return dict(rows=len(rows),seeds=decision.seeds,qualified=decision.qualified,reason=decision.reason,positive_pairs=decision.positive_pairs,evidence_sha=decision.evidence_sha,scope='actual aggregate native role pairs; sham/retention not qualified; no AGD settlement or new physical ticks')
