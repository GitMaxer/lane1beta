"""Train-only trace consolidation for the disposable sleep experiment."""
from __future__ import annotations

from dataclasses import dataclass
from functools import wraps

import torch

from tools.probes.native_full_vocab_retention import frozen_competitor_fit
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from .policy import FRACTIONS, TrainingPolicy, margins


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
def drift_axis(reads, labels, repeats, anchors=None):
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
    constraints = centers
    if anchors is not None:
        if (anchors.ndim != 2 or not len(anchors) or anchors.size(1) != x.size(1)
                or not torch.isfinite(anchors).all()):
            raise ValueError("invalid calibration reads")
        constraints = torch.cat((centers, anchors.double()))
    _, s, vh = torch.linalg.svd(constraints, full_matrices=False)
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
    leak = float((constraints @ axis.double()).abs().max())
    fraction = float((delta @ axis.double()).square().sum() / delta.square().sum())
    if leak > 1e-5 or not 0 < fraction <= 1.000001:
        raise ValueError("invalid drift estimate")
    return axis, {"axis_sha256": data_sha256(axis), "centroid_leak_max": leak,
                  "within_variance_fraction": fraction, "constraint_rank": len(span)}


def native_scores(x, w, axis=None):
    """Match the single-vector FP32 read, also for the unchanged competitors."""
    return torch.stack([(r if axis is None else r - (r @ axis) * axis) @ w for r in x])


@torch.no_grad()
def guarded_step(w, columns, delta, scale, anchors, axis):
    """Test each step on a detached full-width projector before any live write."""
    x, y = anchors
    y = torch.tensor(y, dtype=torch.long)
    old = native_scores(x, w)
    baseline = margins(old, y)
    keep = baseline > 0
    if not keep.any() or not torch.isfinite(old).all():
        raise ValueError("no valid calibration margins")
    staged = w.clone()
    for fraction in FRACTIONS:
        step = scale * fraction
        staged[:, columns] = w[:, columns] + step * delta
        scores = native_scores(x, staged, axis)
        after = margins(scores, y)
        slack = after[keep] - .5 * baseline[keep]
        if torch.isfinite(scores).all() and (slack >= 0).all():
            return staged[:, columns], step, dict(
                fraction=fraction, protected=int(keep.sum()), min_slack=float(slack.min()),
                margins_before=baseline.tolist(), margins_after=after.tolist())
    raise RuntimeError("no safe calibration step, including unchanged weights")


def installed_metrics(loop, reads, labels, cols, origin, frozen, pin):
    """Rescore live FP32 weights, independently of the optimizer and its FP64 loss."""
    w = loop.w_projector
    digest = data_sha256(w[:, frozen])
    if digest != pin:
        raise RuntimeError("a frozen competitor changed")
    scores = torch.stack([loop.decoder_input(r) @ w for r in reads])
    if not torch.isfinite(scores).all():
        raise RuntimeError("nonfinite deployed readout")
    target = torch.tensor(labels)
    gold = scores.gather(1, target[:, None]).flatten().double()
    nll = torch.logsumexp(scores.double(), dim=1) - gold
    movement = (w[:, cols].double() - origin.double()).norm()
    scores[:, cols] = -torch.inf
    rival, ids = scores.max(1)
    return dict(loss=float(nll.sum() + .05 * movement.square()), nll=float(nll.sum()),
                movement=float(movement), unsupported_before=pin, unsupported_after=digest,
                strongest_unsupported=ids.tolist(), margin_vs_unsupported=(gold-rival).tolist())


@torch.no_grad()
def consolidate(loop, reads, labels, axis, mode, anchors=None):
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
    if anchors is not None:
        cues, targets = anchors
        if (cues.shape != (len(targets), w.size(0)) or not targets
                or cues.dtype != w.dtype or not torch.isfinite(cues).all()
                or not set(targets).issubset(labels)):
            raise ValueError("invalid calibration evidence")
        if use_axis and float((cues @ axis).abs().max()) > 1e-5:
            raise RuntimeError("axis moves a calibration read")
        # Give each fresh event the same multiplicity as its archived group.
        copies, remainder = divmod(len(labels), 16)
        if remainder or copies < 2:
            raise ValueError("unbalanced archived evidence")
        reads = torch.cat((reads, cues.repeat((copies, 1))))
        labels = list(labels) + list(targets) * copies
    x = torch.stack([r - (r @ axis) * axis for r in reads]) if use_axis else reads
    before = data_sha256(w)
    receipt = {"mode": mode, "before": before, "axis": use_axis, "fit": None}
    if fit:
        proposal, active, diagnostics = frozen_competitor_fit(w, x, labels, ids, ridge=.1, max_iter=40)
        cols = list(active)
        frozen = torch.ones(w.size(1), dtype=torch.bool)
        frozen[cols] = False
        if not frozen.any():
            raise ValueError("expected at least one frozen competitor")
        pin = data_sha256(w[:, frozen])
        origin = w[:, cols]
        delta = proposal[:, cols] - origin
        del proposal
        cap = .5 * float(w[:, cols].norm())
        scale = min(1., cap / max(float(delta.norm()), 1e-12))
        if anchors is None:
            target = w[:, cols] + scale * delta
        else:
            target, scale, guard = guarded_step(w, cols, delta, scale, anchors,
                                                axis if use_axis else None)
            diagnostics["calibration"] = guard
            diagnostics["fit_observations"] = len(labels)
        if not torch.isfinite(target).all() or scale < 0:
            raise RuntimeError("invalid replay correction")
        receipt["fit"] = {**diagnostics, "active": cols, "scale": scale,
                          "cap": cap, "applied_norm": float((target - w[:, cols]).norm())}
    if data_sha256(w) != before or w is not loop.w_projector:
        raise RuntimeError("projector changed during consolidation")
    if use_axis:
        loop.set_decoder_axis(axis)
    if fit:
        if scale:
            w[:, cols] = target
        installed = installed_metrics(loop, reads, labels, cols, origin, frozen, pin)
        if installed["movement"] > cap + 1e-5 or not torch.equal(w[:, cols], target):
            raise RuntimeError("unexpected installed step")
        receipt["fit"]["installed"] = installed
        if anchors is not None:
            live = torch.stack([loop.decoder_input(r) @ w for r in cues])
            if margins(live, torch.tensor(targets)).tolist() != guard["margins_after"]:
                raise RuntimeError("staged calibration and installed scores disagree")
    receipt["after"] = data_sha256(w)
    receipt["axis_sha256"] = data_sha256(loop.decoder_axis) if use_axis else None
    return receipt
