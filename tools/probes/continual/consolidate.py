"""Train-only trace consolidation for the disposable sleep experiment."""
from __future__ import annotations

from dataclasses import dataclass
from functools import wraps

import torch

from tools.probes.native_full_vocab_retention import frozen_competitor_fit
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from .policy import TrainingPolicy


@dataclass(frozen=True)
class Trace:
    key: str
    slot: int
    token: int
    tick: int
    read: torch.Tensor


class RecordingPolicy(TrainingPolicy):
    """Observe the native decoder immediately before its bound lesson is spent."""

    def __init__(self, eos):
        super().__init__("compensated", eos)
        self.traces = []
        self.pending = []

    def prepare(self, lessons):
        if self.pending or len(lessons) != 12 or any(c.split != "train" for c in lessons):
            raise ValueError("expected one complete train wave")
        self.pending = [(c.key, slot, t) for c in lessons
                        for slot, t in enumerate((c.target, self.eos))]

    def wrap(self, loop, second):
        learn = super().wrap(loop, second)

        @wraps(learn)
        def record(out, target, token_ids, **kwargs):
            if not self.pending or self.pending[0][2] != target:
                raise RuntimeError("unmatched lesson")
            key, slot, _ = self.pending[0]
            x = loop.decoder_input(loop.last_features).detach().clone()
            result = learn(out, target, token_ids, **kwargs)
            self.pending.pop(0)
            receipt = self.receipts[-1]
            if receipt["eventful"] and receipt["updated"]:
                self.traces.append(Trace(key, slot, target, receipt["frames"][-1], x))
                receipt["read_sha256"] = data_sha256(x)
            return result
        return record


def training_matrix(traces, cases, eos):
    """Balance each (training prompt, position) with the same number of real reads."""
    targets = {(c.key, pos): t for c in cases if c.split == "train"
               for pos, t in enumerate((c.target, eos))}
    groups = {key: [] for key in targets}
    previous = 0
    for t in traces:
        key = (t.key, t.slot)
        if key not in targets or t.token != targets[key] or t.tick <= previous:
            raise ValueError("unverified, unordered or heldout trace")
        previous = t.tick
        if (t.read.ndim != 1 or t.read.dtype != torch.float32 or t.read.device.type != "cpu"
                or not torch.isfinite(t.read).all() or t.read.norm() == 0):
            raise ValueError("invalid physical read")
        groups[key].append(t)
    count = min(map(len, groups.values()), default=0)
    if count < 2:
        raise ValueError("insufficient repeated eventful traces per position")
    kept = [v for rows in groups.values() for v in rows[-count:]]
    return torch.stack([t.read for t in kept]), [t.token for t in kept], count, [t.tick for t in kept]


@torch.no_grad()
def drift_axis(reads, labels, repeats):
    """Top within-prompt variation orthogonal to the span of token centroids."""
    x = reads.double()
    if (x.ndim != 2 or x.size(0) != len(labels) or not torch.isfinite(x).all()
            or repeats < 2 or x.size(0) % repeats):
        raise ValueError("invalid repeated training reads")
    grouped = x.reshape(-1, repeats, x.size(1))
    y = torch.tensor(labels)
    if not (y.reshape(-1, repeats) == y[::repeats, None]).all():
        raise ValueError("mixed targets within one repeated prompt")
    centers = torch.stack([x[y == t].mean(0) for t in sorted(set(labels))])
    _, s, vh = torch.linalg.svd(centers, full_matrices=False)
    span = vh[s > s[0] * 1e-8]
    delta = (grouped - grouped.mean(1, keepdim=True)).reshape_as(x)
    residual = delta - (delta @ span.T) @ span
    _, singular, directions = torch.linalg.svd(residual, full_matrices=False)
    if singular[0] <= max(1e-10, float(delta.norm()) * 1e-8):
        raise ValueError("no independent drift direction")
    axis = directions[0].float()
    if axis[axis.abs().argmax()] < 0:
        axis.neg_()
    axis = axis.contiguous()
    leak = float((centers @ axis.double()).abs().max())
    fraction = float((delta @ axis.double()).square().sum() / delta.square().sum())
    if leak > 1e-5 or not 0 < fraction <= 1.000001:
        raise ValueError("invalid drift estimate")
    return axis, {"axis_sha256": data_sha256(axis), "centroid_leak_max": leak,
                  "within_variance_fraction": fraction, "centroid_rank": len(span)}


@torch.no_grad()
def consolidate(loop, reads, labels, axis, mode):
    """Stage an optional read transformation and bounded full-vocabulary rehearsal."""
    if mode not in ("native", "axis", "replay", "joint"):
        raise ValueError("unknown intervention")
    require_quiescent_prediction_credit(loop, "sleep experiment")
    w = loop.w_projector
    ids = list(loop.token_ids)
    if (getattr(loop, "decoder_axis", None) is not None or not loop.learning_enabled
            or not loop.projector_updates_enabled or ids != list(range(w.size(1)))
            or w.ndim != 2 or w.dtype != torch.float32 or w.device.type != "cpu"
            or not torch.isfinite(w).all() or reads.shape != (len(labels), w.size(0))
            or not torch.isfinite(reads).all() or not labels):
        raise ValueError("invalid projector or traces")
    use_axis = mode in ("axis", "joint")
    fit = mode in ("replay", "joint")
    if use_axis:
        loop._validate_axis(axis)
    x = reads - (reads @ axis)[:, None] * axis if use_axis else reads
    before = data_sha256(w)
    receipt = {"mode": mode, "before": before, "axis": use_axis, "fit": None}
    if fit:
        proposal, active, diagnostics = frozen_competitor_fit(w, x, labels, ids, ridge=.1, max_iter=40)
        cols = list(active)
        delta = proposal[:, cols] - w[:, cols]
        cap = .5 * float(w[:, cols].norm())
        scale = min(1., cap / max(float(delta.norm()), 1e-12))
        target = w[:, cols] + scale * delta
        if not torch.isfinite(target).all() or not scale > 0:
            raise RuntimeError("invalid replay correction")
        receipt["fit"] = {**diagnostics, "active": cols, "scale": scale,
                          "cap": cap, "applied_norm": float((target - w[:, cols]).norm())}
    if data_sha256(w) != before or w is not loop.w_projector:
        raise RuntimeError("projector changed during consolidation")
    if use_axis:
        loop.set_decoder_axis(axis)
    if fit:
        w[:, cols] = target
    receipt["after"] = data_sha256(w)
    receipt["axis_sha256"] = data_sha256(loop.decoder_axis) if use_axis else None
    return receipt
