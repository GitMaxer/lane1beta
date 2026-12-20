"""One event-scoped representation of the complementary perspective.

A coordinate change, independent of vocabulary size. The second half of a
role product is odd in the learned role contrast. The first is even.
"""
from __future__ import annotations

import math
import torch


def validate_gate(gate):
    if (not isinstance(gate, torch.Tensor) or gate.dtype != torch.float64 or
            gate.shape != (129,) or not torch.isfinite(gate).all()):
        raise ValueError("Invalid partner read gate")


def validate_trace(trace):
    if (not isinstance(trace, torch.Tensor) or trace.shape != (128,) or
            not trace.is_floating_point() or not torch.isfinite(trace).all()):
        raise ValueError("Invalid partner event trace")


def counterpart(product):
    validate_trace(product)
    return torch.cat((product[:64], -product[64:]))


def design(features):
    # Current afferent event and the changing history, both upstream of the
    # read operation. No language index, token ID, prompt or external cue.
    x = features[..., :128].double()
    return torch.cat((x, torch.ones_like(x[..., :1])), dim=-1)


@torch.no_grad()
def fit_gate(features, paired, ridge):
    """Learn *when* to retrieve from independently verified continuation events."""
    if (not isinstance(features,torch.Tensor) or not isinstance(paired,torch.Tensor)
            or features.ndim != 2 or features.shape[1] < 128 or
            not features.is_floating_point() or not torch.isfinite(features).all()
            or not (features[:, :128].norm(dim=1)>0).all()
            or paired.dtype != torch.bool or paired.shape != (len(features),)
            or not paired.any() or paired.all() or not math.isfinite(ridge) or ridge <= 0):
        raise ValueError("Need positive and negative observed retrieval examples")
    x = design(features)
    gram = x.T @ x
    gram.diagonal().add_(ridge)
    gate = torch.linalg.solve(gram, x.T @ paired.to(x))
    validate_gate(gate)
    return gate


def activation(features, gate):
    validate_gate(gate)
    return (design(features) @ gate.to(features.device)).clamp(0, 1)


def read_population(features, trace, gate):
    """A bounded pre-projector interpolation. The caller must enforce the event gate."""
    validate_trace(trace)
    if not trace.count_nonzero():
        return features[384:512].clone()
    return torch.lerp(features[384:512], trace.to(features), activation(features, gate).to(features))


def _orientation(trace):
    """Signed even/odd correlation of the stored complementary view.

    The minus restores the requested perspective. The symmetric denominator
    bounds the correlation by one, including for non-unit activity.
    """
    a,b=trace.chunk(2,dim=-1)
    energy=trace.square().sum(-1,keepdim=True)
    return -2*(a*b).sum(-1,keepdim=True)/torch.where(energy>0,energy,1.)


def scene_read(features,trace,gate):
    """Current continuation only. No token, position, label or clock index."""
    if (features.shape[-1]!=516 or trace.shape!=features.shape[:-1]+(128,)
            or not trace.is_floating_point() or not trace.isfinite().all()):
        raise ValueError("Invalid scene read layout")
    trace=trace.to(features)
    partner=activation(features,gate).to(features).unsqueeze(-1)*trace
    transition=_orientation(trace)*features[...,:128]
    return torch.cat((partner,transition),dim=-1)


def scene_credit(features,trace,gate,credit):
    """Local transpose of the read. The earlier event and gate are fixed."""
    validate_gate(gate)
    validate_trace(trace)
    if features.shape!=(772,) or credit.shape!=features.shape:
        raise ValueError("Missing scene credit")
    trace=trace.to(credit)
    g=gate.to(credit.device)
    raw=design(features)@g
    slope=((raw>0)&(raw<1)).to(credit)
    result=credit[:516].clone()
    result[:128].add_(_orientation(trace)*credit[644:])
    result[:128].add_(slope*(credit[516:644]@trace)*g[:128].to(credit))
    return result
