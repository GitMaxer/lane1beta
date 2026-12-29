"""Training-only calibration for the native CPU coincidence decoder."""
from __future__ import annotations

import torch

from tools.probes.swr.transfer import margins
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from ziwago.organism.trainer_handoff import data_sha256


def samples(banks, replay, multi, *, daytime=False):
    """Fixed total mass per prompt even when one observation is unavailable."""
    if daytime and replay:
        raise ValueError("daytime feedback cannot claim SWR credit")
    if (len(banks) != 3 or not banks[-1] or (not daytime and not replay)
            or len(set(replay)) != len(replay)):
        raise ValueError("invalid calibration or replay dose")
    latest = banks[-1]
    if not set(replay).issubset(latest) or any(set(b)-set(latest) for b in banks):
        raise ValueError("missing final training pair")
    chosen = banks if multi else banks[-1:]
    rows, labels, mass, counts = [], [], [], {}
    for key, (_, pair) in latest.items():
        seen = [b[key] for b in chosen if key in b]
        counts[key] = len(seen)
        for x, y in seen:
            if (pair != y or len(pair) != 2 or pair[0] == pair[1] or x.ndim != 2 or len(x) != 2
                    or x.dtype != torch.float32 or not torch.isfinite(x).all()
                    or not (x.norm(dim=1) > 0).all()):
                raise ValueError("inconsistent physical teaching pair")
            rows.append(x)
            labels.extend(pair)
            mass.extend([(1.5 if key in replay else 1.) / len(seen)] * 2)
    return torch.cat(rows), labels, torch.tensor(mass, dtype=torch.double), counts


def nuisance_axis(banks):
    """Remove a shared waking variation orthogonal to the last word and STOP reads."""
    latest = banks[-1]
    base = torch.cat([x for x, _ in latest.values()]).double()
    deltas = [x[0].double()-latest[k][0][0].double() for b in banks[:-1] for k, (x, _) in b.items()]
    if not deltas:
        raise ValueError("no paired waking states")
    delta = torch.stack(deltas)
    _, s, vh = torch.linalg.svd(base, full_matrices=False)
    span = vh[s > s[0]*1e-8]
    residual = delta - (delta @ span.T) @ span
    _, singular, directions = torch.linalg.svd(residual, full_matrices=False)
    if singular[0] < 1e-7:
        raise ValueError("no identifiable direction outside the protected span")
    u = directions[0]
    axis = (u * u[u.abs().argmax()].sign()).float()
    leak = float((base @ axis.double()).abs().max())
    if not leak < 1e-5:
        raise RuntimeError("projection affects current anchors")
    return axis, dict(sha=data_sha256(axis), pairs=len(delta), protected_rank=len(span),
                      max_overlap=leak, fraction=float(singular[0].square()/delta.square().sum()))


def centered_update(w, x, labels, mass, cols, ridge=.1):
    """Solve a small weighted ridge system for changes to supported columns only."""
    xx = x.double()
    current = xx @ w[:, cols].double()
    gold = torch.tensor([cols.index(t) for t in labels])
    gap = xx.new_tensor([2.5, 4.]).repeat(len(x)//2)
    contrast = torch.eye(len(cols), dtype=xx.dtype)[gold] - 1./len(cols)
    # Keep the mean active score and request a positive within-set margin.
    residual = contrast*gap[:, None] - (current-current.mean(1, keepdim=True))
    system = xx @ xx.T + torch.diag(ridge / mass)
    return (xx.T @ torch.linalg.solve(system, residual)).to(w)


@torch.no_grad()
def consolidate(loop, banks, replay, mode):
    """Apply a supervised sleep fit or a uniform waking fit with no SWR credit."""
    require_quiescent_prediction_credit(loop, "waking-state consolidation")
    w = loop.w_projector
    if (mode not in ("single", "multi", "stable", "day") or not loop.learning_enabled
            or not loop.projector_updates_enabled or getattr(loop, "decoder_axis", None) is not None
            or w.dtype != torch.float32 or w.device.type != "cpu"
            or list(loop.token_ids) != list(range(w.shape[1]))):
        raise ValueError("ineligible decoder")
    x, labels, mass, counts = samples(banks, replay, mode != "single", daytime=mode == "day")
    cols = sorted(set(labels))
    if (len(set(labels[1::2])) != 1 or labels[1] in labels[::2]
            or min(cols) < 0 or max(cols) >= w.size(1) or x.size(1) != w.size(0)):
        raise ValueError("invalid active vocabulary or STOP")
    frozen = torch.ones(w.size(1), dtype=torch.bool)
    frozen[cols] = False
    latest = banks[-1]
    old = margins(w, latest)
    record = dict(before=data_sha256(w), frozen_before=data_sha256(w[:, frozen]), columns=cols,
                  replay=replay, anchors=[k for k in latest if k not in replay], counts=counts,
                  mass=float(mass.sum()), original=old.tolist(), axis=None)
    step = centered_update(w, x, labels, mass, cols)
    cap = .75 * float(w[:, cols].norm())
    scale = min(1., cap / max(float(step.norm()), 1e-12))
    candidate = w.clone()
    keep = old > 0
    for fraction in (1., .5, .25, .125, .0625, .03125, 0.):
        candidate[:, cols] = w[:, cols] + (scale*fraction)*step
        proposed = margins(candidate, latest)
        if (proposed[keep] >= .5*old[keep]).all():
            break
    movement = float((candidate[:, cols]-w[:, cols]).norm())
    if (not movement <= cap+1e-5 or not torch.isfinite(candidate).all()
            or data_sha256(candidate[:, frozen]) != record["frozen_before"]):
        raise RuntimeError("invalid candidate")
    axis = None
    expected = proposed
    if mode == "stable" and movement:
        axis, info = nuisance_axis(banks)
        # Match the native per-vector FP32 projection and score the actual vocabulary.
        projected = {k: (torch.stack([v-(v @ axis)*axis for v in rows]), y)
                     for k, (rows, y) in latest.items()}
        expected = margins(candidate, projected)
        if not (expected[keep] >= .5*old[keep]).all():
            raise RuntimeError("axis invalidated a protected margin")
        record["axis"] = info
    if axis is not None:
        loop.set_decoder_axis(axis)
    if movement:
        w[:, cols] = candidate[:, cols]
    actual = {k: (torch.stack([loop.decoder_input(v) for v in rows]), y)
              for k, (rows, y) in latest.items()}
    installed = margins(w, actual)
    if not torch.equal(w, candidate) or not torch.equal(installed, expected):
        raise RuntimeError("installed readout differs from checked candidate")
    return dict(record, installed=installed.tolist(), after=data_sha256(w),
                frozen_after=data_sha256(w[:, frozen]), movement=movement, cap=cap,
                scale=scale, fraction=fraction, skip=None if movement else "no_safe_step")
