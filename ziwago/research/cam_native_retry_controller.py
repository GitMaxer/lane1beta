"""Experimental, bounded native learned-action controller.

A staged, disposable read-only receiver. Actual raw next+learned EOS plus
same-query current scoped eligible miss/pending can authorize ONE additional
physical search. The first decode rolls back to its post-presentation state;
the next stage uses the original prompt, never generated text. No external
receipt, answer label, inference hook, logits override, W write or learning.
"""
from __future__ import annotations
from dataclasses import dataclass
from contextlib import contextmanager,nullcontext
import math
from types import SimpleNamespace
import torch

from .cam_context import FactKey
from .cam_dht_version import NativeVersionIndex
from .cam_eligible_bucket import eligible_bucket_trial
from .cam_source_availability import AvailabilityPolicy,source_availability_trial
from .cam_stepwise import _identity
from .cam_post_token_recovery import PostTokenRecoveryPolicy,post_token_recovery_trial
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256


@dataclass(frozen=True)
class NativeRetryPolicy:
    mode:str="learned"
    first_events:bool=True
    recovery_windows:int=0
    availability:AvailabilityPolicy=AvailabilityPolicy("epistemic_simplex",1.)
    retry_dwell:str="fixed"
    prune_empty_scope:bool=False
    post_token_recovery:PostTokenRecoveryPolicy|None=None

    def __post_init__(self):
        if (self.mode not in ("none","learned","eligible","always")
                or type(self.first_events) is not bool
                or type(self.recovery_windows) is not int or self.recovery_windows not in (0,1)
                or type(self.availability) is not AvailabilityPolicy
                or type(self.prune_empty_scope) is not bool
                or (self.post_token_recovery is not None and (type(self.post_token_recovery) is not PostTokenRecoveryPolicy or self.recovery_windows!=1))
                or self.retry_dwell not in ("fixed","first_hit","phase_aligned")):
            raise ValueError("Bounded native retry policy required")


def _exact_action(row,next_id,eos_id):
    """Typed raw decoder sequence, not surface/substrings or silent prefixes."""
    ids=row.get("decision_ids")
    raw=row.get("raw_decisions")
    return (type(ids) is list and all(type(i) is int for i in ids) and ids==[next_id,eos_id]
            and row.get("finish_reason")=="learned_eos" and row.get("native_surface_verified") is True
            and type(raw) is list and len(raw)==2
            and all(type(r) is dict and r.get("eventful") is True and type(r.get("argmax")) is int
                    and r.get("argmax")==expected and r.get("selected")==expected
                    and r.get("status")=="selected_by_search" for r,expected in zip(raw,ids,strict=True))
    )


def _eligibility(first):
    """Current scoped physical observation, not absence inferred from text."""
    cue=first["cues"][0];dec=first["decision"]
    return (cue["position"]==0 and cue["scope_status"]==dec["status"]=="known"
            and bool(dec["allowed_ids"]) and cue["supported"] is False
            and cue["state"] in ("pending","searched_miss")
            and type(cue["gate_attempts"]) is int and cue["gate_attempts"]>=0
            and cue["elapsed_hippo_ticks"]-cue["blocked_hippo_ticks"]==cue["gate_attempts"]
            and type(cue["actual_direct_calls_at_cue"]) is int and cue["actual_direct_calls_at_cue"]>=0
            and ((cue["state"]=="pending")==(cue["gate_attempts"]==0))
            and ((cue["state"]=="pending")==(cue["actual_direct_calls_at_cue"]==0))
            and cue["actual_direct_calls_at_cue"]<=sum("actual_ids" in r for r in first["receipts"])
            and set(cue["source_ids"])<=set(dec["allowed_ids"]))


def _choose(first,policy,next_id,eos_id):
    action=_exact_action(first["free"],next_id,eos_id)
    eligible=_eligibility(first)
    if policy.mode=="none":admit=False;why="no_retry_policy"
    elif policy.mode=="always":admit=True;why="explicit_always_control"
    elif policy.mode=="eligible":admit=eligible;why="eligible_control" if eligible else "ineligible_control"
    else:
        admit=action and eligible
        why=("learned_exact_eligible" if admit else "blocked_ineligible_action" if action else
             "missing_learned_action" if eligible else "no_eligible_action")
    return dict(raw_exact_action=bool(action),eligible_incomplete=bool(eligible),admitted=bool(admit),
                reason=why,false_trip=bool(action and not eligible),missed_action=bool(eligible and not action))


def _fresh_recall_hit(ids,allowed,receipts,cursor):
    """Only direct native candidate rows appended in the current tick."""
    if type(cursor) is not int or not 0<=cursor<=len(receipts):
        raise ValueError("Invalid current-tick receipt cursor")
    current=set(ids)&set(allowed)
    indices=[i for i in range(cursor,len(receipts))
             if "actual_ids" in receipts[i] and set(receipts[i]["actual_ids"])&current]
    return sorted({eid for i in indices for eid in receipts[i]["actual_ids"] if eid in current}),indices


def _theta_snapshot(theta):
    # This is read-only clock metadata, not a synthetic event or a receipt.
    from ziwago.memory.dual_hippocampus import ThetaClock
    if type(theta) is not ThetaClock:
        raise ValueError("Exact native theta clock required")
    return dict(mode=theta.mode,cycle_steps=float(theta.cycle_steps),
                token_index=theta._token_index,last_sign=float(theta._last_phase_sign),
                retrieved=bool(theta._retrieved_in_cycle))


def _next_native_gate(clock):
    """Prediction for one real upcoming token event; never advance the clock."""
    if clock["mode"]!="token":
        return None
    steps=clock["cycle_steps"];index=clock["token_index"];sign=clock["last_sign"]
    if (type(index) is not int or index<0 or not math.isfinite(steps) or steps<=0
            or not math.isfinite(sign) or type(clock["retrieved"]) is not bool):
        raise ValueError("Invalid native theta clock snapshot")
    # Same floating operation order as ThetaClock.step: no half-cycle
    # rounding, no assumption that cycle length is an integer.
    frac=((index+1)%steps)/steps
    next_sign=math.sin(2.0*math.pi*frac)
    retrieved=clock["retrieved"] and not (next_sign>0.0 and sign<=0.0)
    return bool(next_sign<=0.0 and not retrieved)


def _raw_generation(core,prompt,recovery_windows,*,post_token_recovery=None):
    """Unscored actual native trajectory with independent raw ledger validation."""
    from ziwago.evaluation.native_generation_probe import _observe_raw_eos,_validate_observed_rollout,_native_clock
    from ziwago.research.cam_delivery import observe_fast_release,validate_fast_release
    start=_native_clock(core);prior=_identity(core)
    with core.evaluation_context(strict_content=True):
        cm=post_token_recovery_trial(core,post_token_recovery,disposable=True) if post_token_recovery is not None else nullcontext(None)
        with cm as recovery_budget,observe_fast_release(core) as observed_release,_observe_raw_eos(core,strict=True,detailed=True,
                frame_hashes=post_token_recovery is not None) as receipts:
            generated=core.pure_neural_generate_response(prompt,max_tokens=3,use_ngrams=False,beam_width=1,branch_factor=1,
                        mesh_recovery_extra_windows=recovery_windows,release_adaptation=True,query_preparation_mode="consistent")
        end=_native_clock(core)
        verified=_validate_observed_rollout(core,SimpleNamespace(prompt=prompt),generated,receipts,start_tick=start,end_tick=end,
                         max_tokens=3,release_adaptation=True,recovery_windows=recovery_windows,detailed=True,post_token=post_token_recovery)
        if post_token_recovery is not None:
            if len(recovery_budget)!=len(receipts):raise RuntimeError("Missing native budget receipt")
            for b,r in zip(recovery_budget,receipts,strict=True):
                if (b["position"]!=r["position"] or b["prefix"]!=r["prefix"] or b["eventful"] is not r["eventful"] or b["argmax"]!=r["argmax"]
                        or b["tick_before"]!=r["tick_before"] or b["tick_after"]!=r["tick_after"] or b["frame_sha256"]!=r["frame_sha256"]):
                    raise RuntimeError("Native budget and independently observed raw receipt differ")
        validate_fast_release(generated,observed_release,True)
        if (generated.get("generation_route")!="beam_decoder" or generated.get("main_beam_entered") is not True
                or generated.get("online_dopamine_imprinted_tokens")!=0 or generated.get("anti_repeat_heuristics_enabled") is not False
                or generated.get("legacy_ngram_request",{}).get("active") is not False
                or generated.get("query_preparation_mode")!="consistent"
                or not 1<=end-start<=256):
            raise RuntimeError("Unexpected native action trajectory or budget")
        ids=list(generated["selected_decoder_decision_token_ids"])
        raw=[]
        for t,r in zip(generated["token_evidence_trace"],receipts,strict=True):
            raw.append(dict(position=r["position"],prefix=list(r["prefix"]),eventful=r["eventful"],argmax=r["argmax"],
                     selected=t["decision"].get("selected_token_id"),status=t["decision"].get("status"),
                     query_sha256=r["query_sha256"],raw_logits_sha256=data_sha256(r["raw_logits"]),
                     logits=r["raw_logits"].tolist(),vocab=r["decoder_tokens"],ticks=r["frame_ticks"],delivery=r["delivery"]))
            if post_token_recovery is not None:raw[-1]["frame_sha256"]=r["frame_sha256"]
        result=dict(decision_ids=ids,surface_ids=list(generated["selected_surface_token_ids"]),
                    observed_output=generated["pure_weight_generated_response"],finish_reason=generated["generation_finish_reason"],
                    learned_eos=generated["stopped_by_learned_eos"],eventless_decisions=sum(not r["eventful"] for r in raw),
                    raw_decisions=raw,physical_ticks=end-start,recovery=dict(generated["mesh_recovery"]),**verified)
        if post_token_recovery is not None:result["post_token_budget"]=recovery_budget
    if _identity(core)!=prior or _native_clock(core)!=start:raise RuntimeError("Native action rollback failed")
    return result


def run_native_retry(core,index,key,*,valid_at,known_at,prompt,next_token_id,policy,
                     anchor_sha256,source_sha256,disposable=False):
    """Execute an explicit bounded staged controller; restore exact owner.

    No caller-supplied action or expected answer. In learned mode only
    independently verified current raw action + eligible incomplete receipt
    authorizes retry. Controls use the same second-stage physical budget.
    """
    from ziwago.organism.evaluation_ownership import require_evaluation_access
    require_evaluation_access(core)
    from .cam_scope_lease import require_retrieval_scope_access
    require_retrieval_scope_access()
    if (disposable is not True or type(index) is not NativeVersionIndex or type(key) is not FactKey
            or type(policy) is not NativeRetryPolicy or not isinstance(prompt,str) or not prompt.strip() or len(prompt)>512
            or any(t in prompt.lower() for t in ("in detail","elaborate","full paragraph","two sentences"))
            or type(next_token_id) is not int or next_token_id==core.eos_token_id or next_token_id not in core.spiking_language_loop.token_ids
            or core._evaluation_depth or core.life.training_active or index.owner is not core.life.hippo.episodic
            or _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256):
        raise ValueError("Exact idle owner-bound disposable retry controller required")
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in (valid_at,known_at)):
        raise ValueError("Explicit finite query scope required")
    query_identity=data_sha256([prompt,key.entity,key.relation,key.context,valid_at,known_at])
    start=core.chemistry.tick
    def stage(mode,n,events,dwell="fixed"):
        stage_anchor=_identity(core)
        q=core.compute_stimulus_vec64(core.encode_text(prompt));qsha=data_sha256(q)
        with eligible_bucket_trial(index,key,valid_at=valid_at,known_at=known_at,mode=mode,disposable=True,prune_empty=policy.prune_empty_scope) as (dec,receipts,exp),source_availability_trial(core,policy.availability,disposable=True,observe_states=True) as cues:
            warm=[];stop_reason={"fixed":"fixed_budget","first_hit":"budget_no_hit","phase_aligned":"budget_no_gate"}[dwell]
            for _ in range(n):
                t=int(core.chemistry.tick);theta=core.life.hippo.theta;before=theta._token_index
                receipt_cursor=len(receipts)
                out=core.life.tick(core,q.clone(),hippocampal_learning_override=False,token_event=events)
                if (int(core.chemistry.tick)!=t+1 or theta._token_index!=before+int(events)
                        or len(out.zone_event_frames)!=1 or out.zone_event_frames[0].tick_id!=t+1):
                    raise RuntimeError("Retry presentation is not an actual contiguous physical tick")
                ids=list(core.life._last_hippo.recalled_episode_ids)
                # Only a NEW actual native direct row in this physical tick
                # can witness a hit. Neither historical retained IDs nor
                # eligible metadata alone is sufficient.
                hit,indices=_fresh_recall_hit(ids,dec["allowed_ids"],receipts,receipt_cursor)
                clock=_theta_snapshot(theta)
                next_gate=_next_native_gate(clock)
                warm.append(dict(tick=t+1,q_sha=qsha,token_index=theta._token_index,ids=ids,
                                 receipt_cursor_before=receipt_cursor,receipt_cursor_after=len(receipts),
                                 hit_ids=hit,hit_receipt_indices=indices,theta_after=clock,next_gate_ready=next_gate))
                if dwell=="first_hit" and hit:
                    stop_reason="native_recall_hit";break
                # Query preparation clears the previous recall by design.
                # Reserve the next native retrieval window for that actual
                # preparation token instead of consuming it in warmup.
                if dwell=="phase_aligned" and next_gate is True:
                    stop_reason="next_native_gate";break
            warm_direct=sum("actual_ids" in r for r in receipts)
            prep=_identity(core)
            free=_raw_generation(core,prompt,policy.recovery_windows,**({"post_token_recovery":policy.post_token_recovery} if policy.post_token_recovery is not None else {}))
            if prep!=_identity(core) or len(cues)!=len(free["raw_decisions"]):
                raise RuntimeError("Action receipt does not bind current physical stage")
            for c,r in zip(cues,free["raw_decisions"],strict=True):
                if c["position"]!=r["position"] or not set(c["source_ids"])<=set(dec["allowed_ids"]):
                    raise RuntimeError("Action receipt source/prefix mismatch")
        prep_direct=cues[0]["actual_direct_calls_at_cue"]-warm_direct
        if prep_direct<0:
            raise RuntimeError("Query prep direct receipt cursor moved backwards")
        # Prediction is not evidence; distinguish actual post-warm direct
        # search, and later mesh consumption, from clock readiness.
        return dict(mode=mode,query_identity=query_identity,anchor_before=stage_anchor,anchor_after=prep,warm=warm,stop_reason=stop_reason,
                    actual_query_prep_direct_calls=prep_direct,
                    cues=cues,decision=dec,receipts=receipts,expansions=exp,free=free)
    first=None;second=None
    with core.evaluation_context(strict_content=True):
        first=stage("native",4,policy.first_events)
        disposition=_choose(first,policy,next_token_id,core.eos_token_id)
        if _identity(core)!=first["anchor_after"] or first["query_identity"]!=query_identity or index.owner is not core.life.hippo.episodic:
            raise RuntimeError("Stale or foreign learned action")
        if disposition["admitted"]:
            second=stage("expand",8,True,policy.retry_dwell)
            if (second["anchor_before"]!=first["anchor_after"] or second["query_identity"]!=query_identity
                    or second["decision"]!=first["decision"] or second["warm"][0]["q_sha"]!=first["warm"][0]["q_sha"]
                    or second["warm"][0]["tick"]!=first["warm"][-1]["tick"]+1):
                raise RuntimeError("Retry scope or staged ownership changed")
        final=second if second is not None else first
        repeat=second is not None and _exact_action(second["free"],next_token_id,core.eos_token_id)
        outcome=dict(final_stage="second" if second is not None else "first",exhausted_repeat_next=bool(repeat),
                     raw_output=final["free"]["observed_output"],raw_decision_ids=final["free"]["decision_ids"],
                     finish_reason=final["free"]["finish_reason"])
    if _identity(core)!=anchor_sha256 or core.chemistry.tick!=start:
        raise RuntimeError("Controller changed disposable receiver")
    return dict(policy=policy.mode,first_events=policy.first_events,recovery_windows=policy.recovery_windows,retry_dwell=policy.retry_dwell,prune_empty_scope=policy.prune_empty_scope,
                next_token_id=next_token_id,eos_id=core.eos_token_id,query_identity=query_identity,
                anchor=anchor_sha256,source_sha256=source_sha256,first=first,second=second,disposition=disposition,
                outcome=outcome,actual_retry_count=int(second is not None),
                physical_ticks=len(first["warm"])+first["free"]["physical_ticks"]+(len(second["warm"])+second["free"]["physical_ticks"] if second is not None else 0),
                state_restored=True,staged_decoder_rollback=True,execution_permitted=False)
