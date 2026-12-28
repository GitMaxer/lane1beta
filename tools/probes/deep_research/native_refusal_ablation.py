"""V626 native replay conditions and reversible actual-column substitutions."""
from __future__ import annotations
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class ReplayCondition:
    name:str
    lessons:tuple
    freeze_eos:bool=False

def replay_conditions(ab,u):
    ab=tuple(ab);u=tuple(u)
    if not ab or not u:raise ValueError("both lesson families required")
    # All mixed conditions have exactly the same inventory and one wave.
    return (ReplayCondition("AB_only",ab),
            ReplayCondition("U_only",u),
            ReplayCondition("AB_then_U",ab+u),
            ReplayCondition("U_then_AB",u+ab),
            ReplayCondition("AB_then_U_frozen_EOS",ab+u,True))

@torch.no_grad()
def replace_exact_eos(w,col,replacement,*,evaluate,pin,physiology_pin):
    """Temporarily use the exact learned column from another stage.

    Evaluation is unintercepted and must restore its own state. The original
    column and full native owner pin are verified afterwards. No logits or
    output manipulation; only the declared trained parameter intervention.
    """
    if replacement.shape!=w[:,col].shape or replacement.dtype!=w.dtype:
        raise ValueError("exact EOS source geometry required")
    original=w[:,col].detach().clone();before=pin();phys=physiology_pin()
    try:
        w[:,col].copy_(replacement)
        if physiology_pin()!=phys or not torch.equal(w[:,col],replacement):
            raise RuntimeError("counterfactual changed more than EOS column")
        intervention=pin()
        out=evaluate()
        if pin()!=intervention:raise RuntimeError("counterfactual evaluation owner drift")
    finally:
        w[:,col].copy_(original)
        if pin()!=before:raise RuntimeError("counterfactual EOS rollback failed")
    return out

@torch.no_grad()
def replace_exact_projector(w,replacement,*,evaluate,pin,physiology_pin):
    if replacement.shape!=w.shape or replacement.dtype!=w.dtype:
        raise ValueError("exact projector source geometry required")
    original=w.detach().clone();before=pin();phys=physiology_pin()
    try:
        w.copy_(replacement)
        if physiology_pin()!=phys or not torch.equal(w,replacement):
            raise RuntimeError("counterfactual changed non-projector state")
        intervention=pin()
        out=evaluate()
        if pin()!=intervention:raise RuntimeError("counterfactual evaluation owner drift")
    finally:
        w.copy_(original)
        if pin()!=before:raise RuntimeError("counterfactual projector rollback failed")
    return out
