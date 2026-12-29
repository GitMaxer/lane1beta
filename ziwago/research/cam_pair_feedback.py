"""Research-only 2x2 forward-write / local-feedback timing intervention.

Only the actual local transpose transport W@e is selected, after the current
native full-vocabulary softmax error has been formed. No logits, event gates,
learning targets, local update order or physical exposure are replaced.
"""
from __future__ import annotations

import torch

MODES=("projector_feedback_pair_start","projector_deferred_virtual_feedback")
GUARDED_MODE="projector_deferred_virtual_guard"
ALL_MODES=MODES+(GUARDED_MODE,)


def begin(s,loop,row):
    from ziwago.organism.trainer_handoff import data_sha256
    W=loop.w_projector
    if row["position"]==0:
        if s.get("feedback_pair") is not None:
            raise RuntimeError("Unsettled local feedback pair")
        snapshot=W.detach().clone()
        s["feedback_pair"]=(row["index"],snapshot)
        row["feedback_pair_start_sha256"]=data_sha256(snapshot)
    elif row["position"]!=1 or s.get("feedback_pair") is None or s["feedback_pair"][0]!=row["index"]-1:
        raise RuntimeError("Missing exact local feedback pair start")


def feedback(s,loop,row,error):
    from ziwago.organism.trainer_handoff import data_sha256
    from ziwago.cortex.spiking_language import _update_projector
    W=loop.w_projector
    start_index,start=s["feedback_pair"]
    if (start.shape != W.shape or start.dtype != W.dtype or start.device != W.device
            or error.shape != (W.shape[1],) or error.dtype != W.dtype or error.device != W.device
            or not torch.isfinite(error).all() or "local_feedback" in row
            or start_index!=row["index"]-row["position"]):
        raise RuntimeError("Invalid witnessed local feedback event")
    if row["position"]==0:
        if not torch.equal(W,start):
            raise RuntimeError("Pair-start owner changed before the first local credit")
        selected=W
    elif s["mode"]==MODES[0]:
        selected=start
    elif s["mode"] in (MODES[1],GUARDED_MODE):
        if not torch.equal(W,start):
            raise RuntimeError("Deferred forward W changed before terminal feedback")
        selected=start.clone()
        prev=s["rows"][start_index]
        first=prev.get("projector_credit")
        if first is not None:
            if first["before_sha256"]!=data_sha256(start) or first["after_sha256"]!=data_sha256(start):
                raise RuntimeError("Virtual feedback lacks exact witnessed first proposal")
            x=torch.tensor(first["feature"],dtype=W.dtype,device=W.device)
            e=torch.tensor(first["error"],dtype=W.dtype,device=W.device)
            _update_projector(selected,x,e,first["requested_gain"],optimizer="sgd",weight_decay=0.)
    else:
        raise RuntimeError("Unexpected local feedback mode")
    ordinary=W@error
    changed=selected@error
    if not torch.isfinite(changed).all():
        raise ValueError("Nonfinite selected local feedback")
    row["local_feedback"]=dict(forward_sha256=data_sha256(W),feedback_sha256=data_sha256(selected),
        pair_start_sha256=data_sha256(start),error=error.detach().cpu().tolist(),
        native_transport=ordinary.detach().cpu().tolist(),selected_transport=changed.detach().cpu().tolist(),
        delta_norm=float((changed.double()-ordinary.double()).norm()))
    return changed


def finish(s,row,updated):
    if bool(row.get("local_feedback")) is not updated:
        raise RuntimeError("Local feedback ledger differs from native event")
    if row["position"]==1:
        if s.get("feedback_pair") is None or s["feedback_pair"][0]!=row["index"]-1:
            raise RuntimeError("Unexpected local feedback settlement")
        s["feedback_pair"]=None
