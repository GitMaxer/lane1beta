"""Research-only actual on-policy recovery labels for an explicit bounded grammar.

The native generator never receives oracle targets. A training-only grammar
labels observed prefixes after strict free-run verification. It deliberately
does not claim that a corrected sequence is canonical exact output.
"""
from __future__ import annotations
import torch
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from ziwago.organism.trainer_handoff import data_sha256
from .native_continual import TrainingCapture,TRAIN_SPLITS,_validate_cases,feature_coordinates
from .shared_probe import projector_binding
from .on_policy_rehearsal import observe_features

def recovery_labels(rows,target,eos,limit=2):
    if type(target) is not int or type(eos) is not int or target==eos or type(limit) is not int or limit<1:raise ValueError("invalid bounded recovery grammar")
    previous=[];kept=[];labels=[];off=[]
    for i,r in enumerate(rows):
        if r["position"]!=i or r["prefix"]!=tuple(previous) or type(r["eventful"]) is not bool:raise ValueError("invalid observed rollout prefix")
        if r["eventful"]:
            if not isinstance(r["feature"],torch.Tensor) or type(r["winner"]) is not int:raise ValueError("missing actual feature")
            if len(kept)<limit:
                kept.append(i);labels.append(eos if previous and previous[-1]==target else target)
                if tuple(previous)!=(target,)[:i]:off.append(i)
            previous.append(r["winner"])
            if r["winner"]==eos and i!=len(rows)-1:raise ValueError("post-terminal row")
        elif i!=len(rows)-1:raise ValueError("post-eventless row")
    return kept,labels,off

@torch.no_grad()
def capture_recovery(core,case,*,max_tokens=3,limit=2):
    loop=core.spiking_language_loop;vocab=tuple(loop.token_ids);eos=core.eos_token_id
    _validate_cases((case,),eos,vocab,TRAIN_SPLITS)
    if len(case.target_ids)!=2 or case.target_ids[-1]!=eos:raise ValueError("single-answer correction task required")
    before=data_sha256(core.export_runtime_state());coords=feature_coordinates(loop);binding=projector_binding(loop)
    with observe_features(core) as observed:
        r=run_native_generation_probe(core,[GenerationCase(case.case_id,case.family_id,case.prompt,("__acquisition__",))],max_tokens=max_tokens)
    if data_sha256(core.export_runtime_state())!=before or feature_coordinates(loop)!=coords or projector_binding(loop)!=binding:raise RuntimeError("actual free rollback failed")
    row=r["rows"][0]
    if not r["observed_rollout_receipts_verified"] or not row["native_surface_verified"] or len(observed)!=len(row["raw_decisions"]):raise RuntimeError("missing strict native receipt")
    for a,b in zip(observed,row["raw_decisions"],strict=True):
        p=b["physical_observation"]
        if (a["position"]!=b["position"] or a["eventful"] is not b["eventful"] or a["winner"]!=b["argmax"] or a["start"]!=p["tick_before"] or a["end"]!=p["tick_after"]):raise RuntimeError("native observation mismatch")
    kept,labels,off=recovery_labels(observed,case.target_ids[0],eos,limit)
    xs=torch.stack([observed[i]["feature"] for i in kept]) if kept else torch.empty((0,loop.d_features),dtype=loop.w_projector.dtype)
    fp=data_sha256(dict(prompt=case.prompt,owner=before,rollout=row["observed_receipt_sha256"],grammar="last_answer_or_correct"))
    capture=TrainingCapture(case.case_id,case.family_id,case.split,fp,vocab,coords,xs,torch.tensor(labels,dtype=torch.long),len(kept),r["physical_ticks"],0)
    return capture,dict(kept=kept,off_prefix=off,targets=labels,observed=row["decision_ids"],finish=row["finish_reason"],actual_ticks=r["physical_ticks"],capture_sha256=data_sha256(vars(capture)),owner_restored=True)
