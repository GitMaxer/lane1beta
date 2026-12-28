"""V598 target-blind, matched physical first-decision Pool C / CA3 ablation.

Use only stock native ablation arguments and exact prefill snapshots. No
replacement scores, answer routing, force-EOS, source cue injection or new
activation. Causal effect is local to the measured disposable query state.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch

ARMS=(("stock",{}),("without_pool_c",{"hippo_pool":True}),
      ("without_ca3",{"ca3":True}),("without_both",{"hippo_pool":True,"ca3":True}))

@dataclass(frozen=True)
class PhysicalRead:
    name:str
    eventful:bool
    input:torch.Tensor
    feature:torch.Tensor
    logits:torch.Tensor
    winner:int|None
    target_rank:int|None
    physical_ticks:int


def _validate(arm):
    if (type(arm) is not PhysicalRead or arm.name not in dict(ARMS)
            or type(arm.eventful) is not bool or type(arm.physical_ticks) is not int or arm.physical_ticks<1
            or any(not isinstance(x,torch.Tensor) or x.device.type!="cpu" or not torch.is_floating_point(x)
                   or x.ndim!=1 or not x.numel() or not bool(torch.isfinite(x).all()) for x in (arm.input,arm.feature,arm.logits))
            or (arm.eventful and (type(arm.winner) is not int or type(arm.target_rank) is not int or arm.target_rank<1))
            or (not arm.eventful and (arm.winner is not None or arm.target_rank is not None))):
        raise ValueError("invalid physical ablation receipt")


def compare_causal_reads(arms):
    if type(arms) is not tuple or len(arms)!=4:raise ValueError("four matched ablation receipts required")
    for a in arms:_validate(a)
    d={a.name:a for a in arms}
    if set(d)!=set(dict(ARMS)):raise ValueError("duplicate or unmatched ablation arm")
    stock=d["stock"]
    out={}
    for name in ("without_pool_c","without_ca3","without_both"):
        a=d[name]
        if any(x.shape!=y.shape for x,y in zip((stock.input,stock.feature,stock.logits),(a.input,a.feature,a.logits),strict=True)):
            raise ValueError("physical representation geometry changed")
        di=(a.input.double()-stock.input.double())
        df=(a.feature.double()-stock.feature.double())
        dz=(a.logits.double()-stock.logits.double())
        out[name]=dict(input_l2=float(di.norm()),feature_l2=float(df.norm()),logit_max_abs=float(dz.abs().max()),
                       eventful_stock=stock.eventful,eventful_ablated=a.eventful,
                       event_lost=stock.eventful and not a.eventful,
                       event_gained=a.eventful and not stock.eventful,
                       raw_winner_changed=(stock.winner!=a.winner) if stock.eventful and a.eventful else None,
                       target_rank_delta=a.target_rank-stock.target_rank if stock.eventful and a.eventful else None,
                       physical_ticks_delta=a.physical_ticks-stock.physical_ticks)
    # A conditional interaction at fixed prefill, not general independence.
    all_eventful=all(a.eventful for a in arms)
    interaction=d["without_both"].feature.double()-d["without_pool_c"].feature.double()-d["without_ca3"].feature.double()+stock.feature.double()
    return dict(paired=out,feature_factorial_interaction_l2=float(interaction.norm()) if all_eventful else None,
                all_arms_eventful=all_eventful,execution_permitted=False)
