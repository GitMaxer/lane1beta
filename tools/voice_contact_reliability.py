"""Laboratory estimate of repeatable tuning beyond the zone afferent.

Calibration uses paired TRAIN events observed independently and in a stream.
No vocabulary, supervised token, wall clock or held-out vector enters estimate().
"""
import torch
import torch.nn.functional as F


@torch.no_grad()
def estimate(cold, warm):
    if (cold.shape!=warm.shape or cold.ndim!=2 or len(cold)<2 or not cold.shape[1]
            or cold.device!=warm.device or not all(v.is_floating_point() and v.isfinite().all()
                                                    for v in (cold,warm))):
        raise ValueError("Expected paired finite contrasts from at least two events")
    a,b=(v.double() for v in (cold,warm))
    a=a-a.mean(0)
    b=b-b.mean(0)
    power=(a.square()+b.square()).sum(0)
    repeat=2*(a*b).sum(0)
    if not power.isfinite().all() or not repeat.isfinite().all():
        raise ValueError("Non-finite contact power")
    return (repeat / power.masked_fill(power==0,1)).clamp(0,1)


@torch.no_grad()
def project(cell, zone, gain):
    if (gain.shape!=cell.shape or cell.shape!=zone.shape or not gain.isfinite().all()
            or (gain<0).any() or (gain>1).any()):
        raise ValueError("Invalid contact reliability")
    if not gain.any():
        return zone.clone()
    return F.normalize(zone + gain.to(cell)*(cell-zone),dim=0)


@torch.no_grad()
def event_contrasts(rows):
    """Match questions by the stimulus before the question, never by target."""
    pairs={}
    for prompt,cold,warm in rows:
        event,sep,question=prompt.partition(". ")
        if not sep or not question:
            raise ValueError("Missing query boundary")
        pairs.setdefault(event,[]).append((question,cold,warm))
    left,right=[],[]
    for pair in pairs.values():
        if len(pair)!=2 or pair[0][0]==pair[1][0]:
            raise ValueError("Expected a complete role pair")
        (_,a,b),(_,c,d)=sorted(pair,key=lambda v:v[0])
        if not all(pack["cell"].any() for pack in (a,b,c,d)):
            continue
        def residual(v):
            return v["cell"]-v["zone"]
        left.append(residual(a)-residual(c))
        right.append(residual(b)-residual(d))
    if len(left)<2:
        raise ValueError("Too few complete TRAIN contrasts")
    return torch.stack(left),torch.stack(right)
