"""Detached gradient-scored whole-sequence rehearsal selection (V28 candidate).

All inputs are already-acquired TrainingCapture receipts. This cannot
save acquisition ticks; it chooses a bounded subset for a subsequent
local projector fit. Reference gradients use explicit separate TRAIN
families, never closed-loop holdout labels. Uses centered LocalProjector
least-squares gradient, not a recurrent native gradient or reward.
"""
from __future__ import annotations
import math
import random
import torch
from .native_continual import TrainingCapture,TRAIN_SPLITS


def centered_gradient(capture,weights):
    if (type(capture) is not TrainingCapture or capture.split not in TRAIN_SPLITS
            or not isinstance(weights,torch.Tensor) or weights.ndim!=2
            or weights.device.type!="cpu" or not weights.is_floating_point()
            or weights.shape!=(capture.features.shape[1],len(capture.vocabulary))
            or not torch.isfinite(weights).all() or len(capture.features)==0):
        raise ValueError("eventful native training receipt and finite projector required")
    x=capture.features.double()
    residual=x@weights.double()+1./len(capture.vocabulary)
    label=torch.tensor([capture.vocabulary.index(i) for i in capture.targets.tolist()],dtype=torch.long)
    residual[torch.arange(len(x)),label]-=1.
    gradient=x.T@residual/len(x)
    if not torch.isfinite(gradient).all():raise ValueError("nonfinite local gradient")
    return gradient


def select_rehearsal(candidates,references,weights,*,count,policy,seed=0,diversity=.25):
    """Fixed whole-capture count with equal replay position inventory.

    All candidates must have the same number of eventful positions and
    observed total physical ticks; otherwise 'same count' is not a matched
    resource budget. Random/norm/alignment/diverse compare identical pool.
    """
    if (type(candidates) not in (tuple,list) or type(references) not in (tuple,list)
            or not candidates or not references or type(count) is not int or not 1<=count<=len(candidates)
            or policy not in ("random","norm","alignment","diverse") or type(seed) is not int
            or type(diversity) not in (int,float) or not math.isfinite(diversity) or diversity<0
            or any(type(c) is not TrainingCapture for c in (*candidates,*references))):
        raise ValueError("explicit bounded receipt selection required")
    all_c=(*candidates,*references)
    if (len({c.case_id for c in all_c})!=len(all_c)
            or len({c.prefill_sha256 for c in all_c})!=len(all_c)
            or len({c.coordinates_sha256 for c in all_c})!=1
            or len({c.vocabulary for c in all_c})!=1
            or {c.family_id for c in candidates}&{c.family_id for c in references}
            or len({(len(c.features),c.physical_ticks,c.observed_positions,c.eventless_positions) for c in candidates})!=1):
        raise ValueError("receipt leakage, incompatible coordinates or unmatched budgets")
    gradients=[centered_gradient(c,weights).flatten() for c in candidates]
    ref=torch.stack([centered_gradient(c,weights).flatten() for c in references]).mean(0)
    ref_norm=ref.norm()
    norms=[float(g.norm()) for g in gradients]
    scores=[float(g@ref/(g.norm()*ref_norm).clamp_min(1e-30)) for g in gradients]
    if policy in ("alignment","diverse") and float(ref_norm)<1e-15:
        raise ValueError("no meaningful separate reference gradient")
    if policy=="random":
        selected=random.Random(seed).sample(range(len(candidates)),count)
    else:
        selected=[]
        while len(selected)<count:
            def utility(i):
                if policy=="norm":return norms[i]
                if policy=="alignment":return scores[i]
                x=gradients[i]
                overlap=max((float(x@gradients[j]/(x.norm()*gradients[j].norm()).clamp_min(1e-30)) for j in selected),default=0.)
                return scores[i]-diversity*max(overlap,0.)
            i=max((i for i in range(len(candidates)) if i not in selected),key=lambda i:(utility(i),-i))
            selected.append(i)
    chosen=tuple(candidates[i] for i in selected)
    return dict(captures=chosen,selected_case_ids=tuple(c.case_id for c in chosen),
                gradient_norms=norms,reference_alignments=scores,reference_norm=float(ref_norm),
                pool_acquisition_ticks=sum(c.physical_ticks for c in candidates),
                reference_acquisition_ticks=sum(c.physical_ticks for c in references),
                selected_replay_positions=sum(len(c.features) for c in chosen),
                selected_original_ticks=sum(c.physical_ticks for c in chosen),release_permitted=False)
