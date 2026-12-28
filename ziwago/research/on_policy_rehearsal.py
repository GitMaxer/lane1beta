"""Prefix-verified acquisition from actual independently executed native free rollout.

No target enters the native observer. Labels are attached only after a
strict raw rollout receipt and only at actually executed, eventful positions
whose *observed* prefix equals the labelled training prefix. Never restore
a free-path state into teacher path or invent a missing EOS.
"""
from __future__ import annotations
from contextlib import contextmanager
from functools import wraps
import torch

from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from ziwago.organism.trainer_handoff import data_sha256
from .native_continual import TrainingCapture,TRAIN_SPLITS,_validate_cases,feature_coordinates
from .shared_probe import projector_binding
from .active_coverage import capture_with_cost


@contextmanager
def observe_features(core):
    name="_language_token_distribution";native=getattr(core,name)
    had=name in vars(core);prior=vars(core).get(name);rows=[]
    @wraps(native)
    def observed(q,prefix,pos,*args,**kwargs):
        start=core.chemistry.tick
        result=native(q,prefix,pos,*args,**kwargs)
        ids,logits,out,l5=result;end=core.chemistry.tick;loop=core.spiking_language_loop
        event=loop.last_spike_nonzero;frames=[getattr(f,"tick_id",None) for f in out.zone_event_frames]
        if (type(event) is not bool or type(pos) is not int or not isinstance(prefix,list)
                or len(prefix)!=pos or end<=start or frames!=list(range(start+1,end+1))
                or tuple(ids)!=tuple(loop.token_ids) or logits.shape!=(len(ids),) or not torch.isfinite(logits).all()):
            raise RuntimeError("invalid native feature observation")
        feature=loop.decoder_input(loop.last_features).detach().cpu().clone() if event else None
        if feature is not None and (not torch.isfinite(feature).all() or not feature.norm()):
            raise RuntimeError("invalid eventful feature")
        rows.append(dict(position=pos,prefix=tuple(prefix),eventful=event,start=start,end=end,
                         winner=int(ids[int(logits.argmax())]),feature=feature,logits_sha256=data_sha256(logits)))
        return result
    setattr(core,name,observed)
    try:yield rows
    finally:
        if had:setattr(core,name,prior)
        else:delattr(core,name)


def eligible_prefix_rows(rows,labels):
    """Pure selector over observed native trajectories; rejects reordered rows."""
    if type(labels) is not tuple or not labels or any(type(t) is not int for t in labels):
        raise ValueError("explicit training labels required")
    eligible=[];eventless=[];discarded=[];previous=[]
    for i,r in enumerate(rows):
        if r["position"]!=i or r["prefix"]!=tuple(previous) or type(r["eventful"]) is not bool:
            raise ValueError("non-native observed prefix/order")
        if i<len(labels) and tuple(previous)==labels[:i]:
            if r["eventful"]:
                if not isinstance(r["feature"],torch.Tensor):raise ValueError("missing observed feature")
                eligible.append(i)
            else:eventless.append(i)
        else:discarded.append(i)
        if r["eventful"]:
            if type(r["winner"]) is not int:raise ValueError("missing observed winner")
            previous.append(r["winner"])
        elif i!=len(rows)-1:
            raise ValueError("post-terminal eventless row")
    return eligible,eventless,discarded


@torch.no_grad()
def capture_on_policy(core,case,*,max_tokens=2):
    loop=core.spiking_language_loop;vocab=tuple(loop.token_ids)
    _validate_cases((case,),core.eos_token_id,vocab,TRAIN_SPLITS)
    if type(max_tokens) is not int or max_tokens<1:raise ValueError("bounded rollout required")
    before=data_sha256(core.export_runtime_state());coords=feature_coordinates(loop);binding=projector_binding(loop)
    # Neither the observer nor production generation sees even the label
    # text; the auxiliary evaluator uses a harmless fixed reference.
    with observe_features(core) as observed:
        r=run_native_generation_probe(core,[GenerationCase(case.case_id,case.family_id,case.prompt,("__acquisition__",))],max_tokens=max_tokens)
    if data_sha256(core.export_runtime_state())!=before or feature_coordinates(loop)!=coords or projector_binding(loop)!=binding:
        raise RuntimeError("on-policy acquisition did not restore owner")
    row=r["rows"][0]
    if not r["observed_rollout_receipts_verified"] or not row["native_surface_verified"] or len(observed)!=len(row["raw_decisions"]):
        raise RuntimeError("missing strict on-policy observation receipt")
    for a,b in zip(observed,row["raw_decisions"],strict=True):
        p=b["physical_observation"]
        if (a["position"]!=b["position"] or a["eventful"] is not b["eventful"] or a["winner"]!=b["argmax"]
                or a["start"]!=p["tick_before"] or a["end"]!=p["tick_after"]):
            raise RuntimeError("observed feature disagrees with strict free rollout")
    kept,eventless,discarded=eligible_prefix_rows(observed,case.target_ids)
    features=torch.stack([observed[i]["feature"] for i in kept]) if kept else torch.empty((0,loop.d_features),dtype=loop.w_projector.dtype)
    targets=torch.tensor([case.target_ids[i] for i in kept],dtype=torch.long)
    fingerprint=data_sha256(dict(prompt=case.prompt,owner=before,rollout=row["observed_receipt_sha256"]))
    capture=TrainingCapture(case.case_id,case.family_id,case.split,fingerprint,vocab,coords,
                            features,targets,len(kept)+len(eventless),r["physical_ticks"],len(eventless))
    return capture,dict(case_id=case.case_id,kept_positions=kept,eventless_positions=eventless,
        discarded_positions=discarded,unexecuted_gold_positions=list(range(min(len(observed),len(case.target_ids)),len(case.target_ids))),
        observed_decisions=row["decision_ids"],finish=row["finish_reason"],physical_acquisition_ticks=r["physical_ticks"],
        observed_features=[{k:v for k,v in x.items() if k!="feature"}|{"feature_sha256":data_sha256(x["feature"])} for x in observed],
        capture_sha256=data_sha256(vars(capture)),owner_restored=True,release_permitted=False)


@torch.no_grad()
def capture_teacher_positions(core,case):
    """Independent teacher acquisition (including its exploratory free cost)."""
    with observe_features(core) as observed:
        capture,cost=capture_with_cost(core,case,query_preparation_mode="native")
    if len(observed)!=len(case.target_ids)+1:
        raise RuntimeError("expected separate exploratory and teacher calls")
    teacher=observed[1:]
    positions=[i for i,r in enumerate(teacher) if r["eventful"]]
    if any(r["position"]!=i or r["prefix"]!=case.target_ids[:i] for i,r in enumerate(teacher)):
        raise RuntimeError("actual teacher prefix mismatch")
    if positions and not torch.equal(torch.stack([teacher[i]["feature"] for i in positions]),capture.features):
        raise RuntimeError("teacher position feature mismatch")
    return capture,dict(cost=cost,positions=positions,teacher_observed=len(teacher),capture_sha256=data_sha256(vars(capture)))


def match_teacher(capture,teacher_positions,on_policy,policy_receipt):
    """Intersect observed label positions only; never copy features across paths."""
    if (capture.case_id!=on_policy.case_id or capture.family_id!=on_policy.family_id
            or capture.coordinates_sha256!=on_policy.coordinates_sha256 or capture.vocabulary!=on_policy.vocabulary
            or capture.prefill_sha256==on_policy.prefill_sha256):
        raise ValueError("independent same-case acquisition required")
    retained=policy_receipt["kept_positions"]
    if len(teacher_positions)!=len(capture.features) or len(retained)!=len(on_policy.features):
        raise ValueError("inconsistent observation positions")
    common=sorted(set(teacher_positions)&set(retained))
    t=[teacher_positions.index(i) for i in common];p=[retained.index(i) for i in common]
    tx=capture.features[t];px=on_policy.features[p];ty=capture.targets[t];py=on_policy.targets[p]
    if not torch.equal(ty,py):raise ValueError("matched explicit labels differ")
    def subset(r,x,y):
        return TrainingCapture(r.case_id,r.family_id,r.split,r.prefill_sha256,r.vocabulary,r.coordinates_sha256,
                               x,y,len(x),r.physical_ticks,0) if len(x) else None
    return subset(capture,tx,ty),subset(on_policy,px,py),common
