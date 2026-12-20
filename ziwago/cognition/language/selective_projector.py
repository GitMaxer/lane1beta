"""Selective retention during local SLL readout plasticity. No inference path."""
from __future__ import annotations

import numpy as np
import torch


def _project(x, labels, margins, weights, tol, max_sweeps):
    """Minimum squared synaptic change with per-decision margin constraints.

    Hildreth dual coordinate ascent. A multiplier for (i,c) moves the
    verified winner and rival c equally and oppositely along x[i].
    Updating cached scores avoids materializing a [decisions*classes,D*K]
    constraint matrix. Dual variables can be released, not just added.
    """
    gram = x @ x.T
    scores = x @ weights
    rows = np.arange(len(labels))
    correct = (rows, labels)
    dual = np.zeros_like(scores)
    denom = 2 * gram.diagonal()
    for sweep in range(max_sweeps + 1):
        gap = margins[:, None] + scores - scores[correct][:, None]
        gap[correct] = 0
        residual = np.where(dual > 0, np.abs(gap), np.maximum(gap, 0))
        if residual.max() <= tol:
            force = -dual
            force[correct] = dual.sum(axis=1)
            return weights + x.T @ force, sweep, int(np.count_nonzero(dual)), float(residual.max())
        if sweep == max_sweeps:
            break
        for i, c in zip(*np.nonzero(residual > tol)):
            y = labels[i]
            violation = margins[i] + scores[i, c] - scores[i, y]
            change = max(-dual[i, c], violation / denom[i])
            if change:
                dual[i, c] += change
                impulse = gram[i] * change
                scores[:, y] += impulse
                scores[:, c] -= impulse
    raise RuntimeError(f"Unfinished margin projection, residual {residual.max():g}")


@torch.no_grad()
def references(previous, features, labels):
    """Keep strictly correct evidence and its original margin, not an old head.

    labels are *column indices in previous*, never token IDs. Caller supplies
    independently labeled event features with the same encoder. Old vocabulary
    must remain a prefix of the new one. Incorrect or tied decisions do not
    qualify. The floor is the measured former top-one vs runner-up gap.
    """
    matrices = (previous, features)
    if (not all(isinstance(t,torch.Tensor) and t.ndim == 2 and t.device.type == "cpu"
                and t.dtype in (torch.float32,torch.float64) and t.dtype == previous.dtype
                and torch.isfinite(t).all() for t in matrices)
            or not isinstance(labels,torch.Tensor) or labels.device.type != "cpu"
            or labels.dtype != torch.long or labels.shape != (features.shape[0],)
            or not previous.shape[0] == features.shape[1] > 0
            or previous.shape[1] < 2
            or (labels < 0).any() or (labels >= previous.shape[1]).any()):
        raise ValueError("Invalid reference decisions or projector layout")
    old_scores = features.double() @ previous.double()
    # SLL decodes one event at a time. A tiny difference visible in fp64
    # can be a tie (or a different winner) in the actual decoder dtype.
    actual = _event_scores(features, previous)
    if not torch.isfinite(old_scores).all():
        raise ValueError("Non-finite reference score")
    winners = old_scores.topk(2,dim=1)
    floor = winners.values[:,0] - winners.values[:,1]
    mask = ((winners.indices[:,0] == labels) & (floor > 0)
            & (actual.indices[:,0] == labels) & (actual.values[:,0] > actual.values[:,1]))
    return dict(version=1, columns=previous.shape[1], observed=len(labels),
                x=features[mask], y=labels[mask], floor=floor[mask])


def _event_scores(x, w):
    scores = torch.stack([row @ w for row in x]) if len(x) else w.new_empty((0,w.shape[1]))
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite decoder score")
    return scores.topk(2,dim=1)


def _verify_winners(state, result):
    actual = _event_scores(state["x"],result)
    if ((actual.indices[:,0] != state["y"]).any()
            or (actual.values[:,0] <= actual.values[:,1]).any()):
        raise RuntimeError("Cannot preserve verified winners at decoder precision")


def validate(state, width, columns):
    fields={"version","columns","observed","x","y","floor"}
    if not isinstance(state,dict) or set(state)!=fields or state["version"]!=1:
        raise ValueError("Invalid margin reference format")
    x,y,floor=(state[k] for k in ("x","y","floor"))
    if (type(state["columns"]) is not int or not 2 <= state["columns"] <= columns
            or not all(isinstance(t,torch.Tensor) and t.device.type=="cpu" for t in (x,y,floor))
            or x.ndim!=2 or x.shape[1]!=width or x.dtype not in (torch.float32,torch.float64)
            or y.shape!=floor.shape or y.shape!=(len(x),) or y.dtype!=torch.long
            or type(state["observed"]) is not int or state["observed"]<len(x)
            or floor.dtype!=torch.float64 or not torch.isfinite(floor).all() or (floor<=0).any()
            or (y<0).any() or (y>=state["columns"]).any() or not torch.isfinite(x).all()
            or (x.double().norm(dim=1)==0).any()):
        raise ValueError("Invalid retained event constraints")


@torch.no_grad()
def project(proposed,state,*,max_sweeps=4096):
    """Return a new matrix without writing to the candidate or the reference."""
    if (not isinstance(proposed,torch.Tensor) or proposed.ndim!=2 or proposed.device.type!="cpu"
            or not torch.isfinite(proposed).all() or type(max_sweeps) is not int or max_sweeps<1):
        raise ValueError("Invalid proposed update or solver budget")
    validate(state,*proposed.shape)
    if state["x"].dtype!=proposed.dtype:
        raise ValueError("Mixed projector dtype")
    x,y,floor=state["x"].double(),state["y"],state["floor"]
    info = dict(observed=state["observed"], eligible=len(y), at_risk=0, flips_before=0, flips_after=0,
                active_constraints=0, sweeps=0, residual=0., max_shortfall=0., delta=0.)
    if not len(y):
        return proposed.clone(),info
    def gaps(w):
        scores = x @ w.double()
        idx = torch.arange(len(y))
        gold = scores[idx,y]
        scores[idx,y] = -torch.inf
        return gold - scores.amax(dim=1)
    before = gaps(proposed)
    info.update(at_risk=int((before < floor).sum()),flips_before=int((before <= 0).sum()))
    if not info["at_risk"]:
        _verify_winners(state,proposed)
        return proposed.clone(),info
    # Normalize constraints (not weights) to make stopping invariant to
    # rescaling the input. Stop below output arithmetic resolution.
    lengths = x.norm(dim=1)
    a = (x / lengths[:,None]).numpy()
    b = (floor / lengths).numpy()
    w = proposed.detach().double().numpy()
    scale = max(float(np.max(b)),float(np.max(np.abs(a @ w))))
    eps = torch.finfo(proposed.dtype).eps
    tol = max(eps,128*np.finfo(float).eps) * scale
    adjusted,sweeps,active,residual = _project(a,y.numpy(),b,w,tol,max_sweeps)
    result = torch.from_numpy(adjusted).to(proposed)
    after = gaps(result)
    if (not torch.isfinite(result).all() or (after <= 0).any()
            or ((floor-after)/lengths > tol + 4*eps*float(result.double().norm(dim=0).max())).any()):
        raise RuntimeError("Cannot preserve verified margins at output precision")
    _verify_winners(state,result)
    info.update(flips_after=int((after<=0).sum()),active_constraints=active,sweeps=sweeps,
                residual=residual,max_shortfall=float((floor-after).clamp_min(0).max()),
                delta=float((result-proposed).norm()))
    return result,info


def protect(previous, proposed, features, labels, *, max_sweeps=4096):
    return project(proposed,references(previous,features,labels),max_sweeps=max_sweeps)
