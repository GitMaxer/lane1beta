"""Experimental, train-only SGD policy for disposable CPU Flat instances.

Learn from actual native predictions. Protect only previously correct training
decisions in the adaptive arms. No prompt, heldout row or candidate vocabulary
enters the readout update. The caller owns a fresh process for each experiment.
"""
from __future__ import annotations

from functools import wraps
import math
from unittest.mock import patch

import torch

from ziwago.cortex.spiking_language import _PREDICTIONS, _update_projector
from ziwago.organism.trainer_handoff import data_sha256


POLICIES = ("stock", "hard", "adaptive", "compensated")
FRACTIONS = (1., .5, .25, .125, .0625, .03125, 0.)


def margins(scores, labels):
    """True-label minus strongest alternative, including EOS and unseen IDs."""
    target = scores.gather(1, labels[:, None]).squeeze(1)
    other = scores.scatter(1, labels[:, None], -torch.inf).amax(1)
    return target - other


class MarginGuard:
    """Immutable first-skill reference, scoped to one projector and its order."""

    def __init__(self, weights, examples):
        if (weights.ndim != 2 or weights.device.type != "cpu" or weights.dtype != torch.float32
                or not 1 <= weights.shape[0] <= 1024 or not 2 <= weights.shape[1] <= 50257
                or not 1 <= len(examples) <= 72 or not torch.isfinite(weights).all()):
            raise ValueError("invalid CPU projector or training history")
        for x, label in examples:
            if (x.shape != weights.shape[:1] or x.dtype != weights.dtype or x.device != weights.device
                    or not torch.isfinite(x).all() or type(label) is not int
                    or not 0 <= label < weights.shape[1]):
                raise ValueError("invalid native training example")
        rows = torch.stack([x.detach() for x, _ in examples])
        labels = torch.tensor([label for _, label in examples])
        scores = rows @ weights.detach()
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite reference scores")
        initial = margins(scores, labels)
        keep = initial > 0
        self.rows, self.labels = rows[keep], labels[keep]
        self.floors = initial[keep] * .5
        # The hard control from #44 protects all previous directions, even
        # those without correct decisions. The adaptive arm relaxes this span.
        _, s, vh = torch.linalg.svd(rows.double(), full_matrices=False)
        if not s[0] > 0:
            raise ValueError("no nonzero native observations")
        self.basis = vh[s > s[0]*1e-8].T.contiguous()
        self.scratch = None
        self.owner = weights
        self.version = weights._version
        self.signature = data_sha256((rows, labels, self.floors, self.basis))

    def check_owner(self, weights):
        if weights is not self.owner or weights._version != self.version:
            raise RuntimeError("foreign or changed projector")

    def resume_after_restore(self, weights, expected):
        # A verified native evaluation may rebind tensors. Accept only the
        # exact pre-evaluation projector and retain the original margin floor.
        if data_sha256(weights) != expected or data_sha256(self.owner) != expected:
            raise RuntimeError("projector changed across evaluation")
        self.owner, self.version = weights, weights._version

    def report(self):
        return {"basis_rank": self.basis.size(1), "correct_rows": len(self.labels),
                "reference_sha256": self.signature, "margin_fraction": .5}

    @torch.no_grad()
    def apply(self, weights, x, error, gain, mode):
        self.check_owner(weights)
        if (mode not in POLICIES[1:] or not math.isfinite(gain) or not 0 < gain <= 10
                or x.shape != weights.shape[:1] or error.shape != weights.shape[1:]
                or any(t.dtype != weights.dtype or t.device != weights.device
                       or not torch.isfinite(t).all() for t in (x, error))):
            raise ValueError("invalid native SGD proposal")
        v = x.double()
        parallel = self.basis @ (self.basis.T @ v)
        residual = v - parallel
        scale = 1.
        if mode == "compensated":
            # Restore part of the same-read gain lost to projection.
            # Cap compensation and charge the actual applied norm separately.
            scale = min(4., float(v.dot(v) / residual.dot(residual).clamp_min(1e-12)))
        if mode == "hard":
            raw, delta = _update_projector(weights, residual.to(x), error, gain)
            self.version = weights._version
            return {"fraction": 0., "scale": scale, "raw": raw, "delta": delta}
        if not len(self.labels):
            raise RuntimeError("no correct training decisions to protect")
        # Never try a proposal on the live weights. Check the actual rounded
        # matrix with all registered columns before one final installation.
        if self.scratch is None:
            self.scratch = torch.empty_like(weights)
        staged = self.scratch
        for fraction in FRACTIONS:
            direction = (x if fraction == scale == 1.
                         else (scale * residual + fraction * parallel).to(x))
            staged.copy_(weights)
            raw, delta = _update_projector(staged, direction, error, gain)
            scores = self.rows @ staged
            slack = margins(scores, self.labels) - self.floors
            if (math.isfinite(raw) and math.isfinite(delta) and torch.isfinite(scores).all()
                    and bool((slack >= 0).all())):
                weights.copy_(staged)
                self.version = weights._version
                return {"fraction": fraction, "scale": scale, "raw": raw, "delta": delta,
                        "min_slack": float(slack.min())}
        return {"fraction": None, "scale": scale, "raw": 0., "delta": 0.,
                "skip": "no_feasible_step"}


class TrainingPolicy:
    def __init__(self, name, eos):
        if name not in POLICIES:
            raise ValueError("unknown policy")
        self.name, self.eos = name, eos
        self.receipts = []
        self.examples = []
        self.guard = None

    def take_receipts(self):
        rows, self.receipts = self.receipts, []
        return rows

    def start_second(self, weights):
        if self.name == "stock":
            return {"policy": self.name}
        if self.guard is not None:
            raise RuntimeError("cannot reset the margin budget")
        self.guard = MarginGuard(weights, self.examples)
        if self.name != "hard" and not len(self.guard.labels):
            raise RuntimeError("no previously correct training rows")
        return {"policy": self.name, "observations": len(self.examples), **self.guard.report()}

    def wrap(self, loop, second):
        original = loop.learn
        protected = second and self.name != "stock"
        if protected and (self.guard is None or loop.w_projector is not self.guard.owner
                          or getattr(loop, "projector_optimizer", "sgd") != "sgd"
                          or getattr(loop, "projector_weight_decay", 0.) != 0.
                          or not loop.projector_updates_enabled
                          or loop.token_ids != list(range(loop.w_projector.size(1)))):
            raise ValueError("requires exact ordered full vocabulary and plain SGD")

        @wraps(original)
        def learn(out, target, token_ids, *, task_modulation, modulators):
            credit = _PREDICTIONS.get(loop)
            if credit is None or credit[0] is not out:
                raise RuntimeError("unbound credit")
            col = loop.token_to_col[target]
            live = bool(loop.last_spike_nonzero)
            scores = credit[2].detach()
            read = loop.decoder_input(loop.last_features).detach().clone()
            row = {"target": int(target), "eventful": live,
                   "frames": [int(f.tick_id) for f in out.zone_event_frames]}
            if live:
                row.update(winner=int(loop.token_ids[int(scores.argmax())]),
                           rank=1+int((scores > scores[col]).sum()),
                           margin=float(margins(scores[None], torch.tensor([col]))[0]))

            kwargs = dict(task_modulation=task_modulation, modulators=modulators)
            if protected and live:
                # Validate native effective controls before consuming the single-use
                # receipt. Let SLL carry out its own CE and upstream writes first.
                self.guard.check_owner(loop.w_projector)
                mod, _ = loop._learning_control_preflight(task_modulation, modulators)
                gain = loop.learning_rate * min(2.5, max(0., mod))
                if not 0 < gain <= 10:
                    raise ValueError("outside supported projected SGD gain")
                with patch.object(loop, "projector_updates_enabled", False):
                    result = original(out, target, token_ids, **kwargs)
                if result["updated"]:
                    if target == self.eos and row["winner"] == self.eos:
                        change = {"raw": 0., "delta": 0., "skip": "already_correct_eos"}
                    else:
                        change = self.guard.apply(loop.w_projector, read, loop.last_token_error,
                                                  gain, self.name)
                    result["readout_update_norm"] = change["raw"]
                    result["readout_applied_delta_norm"] = change["delta"]
                    row.update(change)
            else:
                result = original(out, target, token_ids, **kwargs)
                if not second and live and result["updated"]:
                    self.examples.append((read, col))
            row.update(updated=result["updated"], delta=result.get("readout_applied_delta_norm"),
                       reason=result.get("skip_reason"))
            self.receipts.append(row)
            return result
        return learn
