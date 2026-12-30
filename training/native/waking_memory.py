"""Session-local protection for native supervised Flat waves, including multi-token answers.

These are teacher-path inputs. A winning stored sequence is not a free-recall score.
The bank never lives on the organism and is never consulted at inference.
"""
from __future__ import annotations

from collections import Counter
import hashlib

import torch

from ziwago.cortex.spiking_language import require_quiescent_prediction_credit


def _scores(loop, records, preview=None):
    """Use actual token IDs and compete against every registered SLL column."""
    gaps = {}
    for key, (x, labels) in records.items():
        scores = x @ loop.w_projector
        if preview is not None:
            cols, proposal = preview
            scores[:, cols] = x @ proposal
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite waking scores")
        target = [loop.token_to_col[t] for t in labels]
        i = torch.arange(len(target), device=scores.device)
        gold = scores[i, target]
        scores[i, target] = -torch.inf
        gaps[key] = gold - scores.amax(dim=1)
    return gaps


def _allowed(core):
    loop = core.spiking_language_loop
    return (core.chemistry.is_awake and not getattr(core, "_evaluation_depth", 0)
            and getattr(core, "learning_enabled", True)
            and getattr(getattr(core, "life", None), "learning_enabled", True)
            and loop.learning_enabled and loop.projector_updates_enabled
            and getattr(loop, "decoder_axis", None) is None
            and loop.w_projector.dtype == torch.float32)


class WakingMemory:
    """One bounded bank per training session. Never carry it to another organism."""

    def __init__(self, core, max_positions=32):
        if type(max_positions) is not int or max_positions < 2:
            raise ValueError("need room for a response and EOS")
        self.core = core
        self.limit = max_positions
        self.records = {}
        self.counts = Counter()
        self.reasons = Counter()

    def report(self):
        return dict(capacity=self.limit, sequences=len(self.records),
                    positions=sum(len(labels) for _, labels in self.records.values()),
                    counts=dict(self.counts), skips=dict(self.reasons))

    def train_wave(self, runtime, pairs, wave_idx=1, training_modules=None, **options):
        """Observe exactly one synchronous wave. Leave the qualified core unchanged."""
        core = self.core
        if getattr(runtime, "core_organism", runtime) is not core:
            raise ValueError("waking memory belongs to a different organism")
        pairs = list(pairs)
        training = [p for p in pairs if getattr(p, "split", "train") == "train" and p.response_ids]
        train = runtime.train_wave_with_neuromodulator_reward
        args = dict(wave_idx=wave_idx, training_modules=training_modules, **options)
        if (not training or "spiking" not in core._normalize_training_modules(training_modules)
                or getattr(core, "_evaluation_depth", 0) or not getattr(core, "learning_enabled", True)):
            return train(pairs, **args)

        wave = self.begin(core, training)
        loop = core.spiking_language_loop
        original = loop.learn
        missing = object()
        prior = vars(loop).get("learn", missing)

        def observe(cortical_out, target_token, *a, **kw):
            # The native learner owns prediction credit. Capture only after
            # consumption, before a later prediction replaces last_features.
            result = original(cortical_out, target_token, *a, **kw)
            wave.observe(target_token, result.get("mesh_winner_count", loop.last_mesh_winner_count),
                         result)
            return result

        loop.learn = observe
        try:
            result = train(pairs, **args)
        finally:
            if prior is missing:
                del loop.learn
            else:
                loop.learn = prior
        result["waking_protection"] = wave.finish()
        return result

    @torch.no_grad()
    def begin(self, core, pairs):
        if core is not self.core:
            raise ValueError("waking memory belongs to a different organism")
        return _Wave(self, pairs)


class _Wave:
    def __init__(self, bank, pairs):
        self.bank = bank
        self.loop = bank.core.spiking_language_loop
        self.skip = None
        self.rows = []
        self.new = {}
        if not _allowed(bank.core):
            self.skip = "inactive"
            return
        if sum(len(p.response_ids)+1 for p in pairs) > bank.limit:
            self.skip = "over_capacity"
            return
        for p in pairs:
            if (getattr(p, "split", "train") != "train" or not getattr(p, "is_final", True)
                    or getattr(p, "is_continuation", False)):
                self.skip = "incomplete_or_unassigned"
                return
            key = hashlib.sha256(",".join(map(str, p.stimulus_ids)).encode("ascii")).digest()
            if key in self.new:
                self.skip = "repeated_prompt"
                return
            self.new[key] = (*p.response_ids, bank.core.eos_token_id)
        self.old = {k: v for k, v in bank.records.items() if k not in self.new}
        self.before = _scores(self.loop, self.old)

    @torch.no_grad()
    def observe(self, target, winners, update):
        if self.skip:
            return
        if not winners or not update.get("updated") or not update.get("readout_applied_delta_norm", 0.) > 0:
            self.skip = "incomplete_credit"
            return
        row = self.loop.decoder_input(self.loop.last_features).detach().to(self.loop.w_projector)
        if not torch.isfinite(row).all() or not row.norm() > 0:
            self.skip = "invalid_input"
            return
        self.rows.append((target, row.clone()))

    def _record(self, reason, *, lost=0, repaired=0, movement=0.):
        stats = self.bank.counts
        stats.update(waves=1, lost=lost, repaired=repaired, installed=int(repaired > 0))
        if reason:
            self.bank.reasons[reason] += 1
        return dict(skip=reason, lost=lost, repaired=repaired, movement=movement,
                    positions_observed=len(self.rows))

    @torch.no_grad()
    def finish(self):
        if self.skip:
            return self._record(self.skip)
        if not _allowed(self.bank.core) or len(self.loop.token_ids) < 2:
            return self._record("inactive")
        require_quiescent_prediction_credit(self.loop, "waking memory protection")
        expected = [t for seq in self.new.values() for t in seq]
        if not expected or [t for t, _ in self.rows] != expected:
            return self._record("incomplete_wave")
        current, i = {}, 0
        for k, labels in self.new.items():
            x = torch.stack([x for _, x in self.rows[i:i+len(labels)]])
            current[k] = (x, labels)
            i += len(labels)
        post = _scores(self.loop, {**self.old, **current})
        lost = [k for k in self.old if self.before[k].min() > 0 >= post[k].min()]
        repaired, movement = self._repair(current, post, lost) if lost else (0, 0.)
        # Refresh only complete winners. A new label for a known cue supersedes
        # the previous target even if the new answer has not been acquired yet.
        for k, v in current.items():
            self.bank.records.pop(k, None)
            if post[k].min() > 0:
                self.bank.records[k] = v
        while sum(len(y) for _, y in self.bank.records.values()) > self.bank.limit:
            del self.bank.records[next(iter(self.bank.records))]
        reason = None if repaired else "unsafe_repair" if lost else "no_interference"
        return self._record(reason, lost=len(lost), repaired=repaired, movement=movement)

    def _repair(self, current, post, lost):
        """Move only breached columns, in directions orthogonal to the current wave."""
        w = self.loop.w_projector
        rows, targets, gaps = [], [], []
        for k in lost:
            x, labels = self.old[k]
            for i, t in enumerate(labels):
                if post[k][i] <= 0:
                    rows.append(x[i])
                    targets.append(self.loop.token_to_col[t])
                    gaps.append(.5*self.before[k][i] - post[k][i])
        cols = sorted(set(targets))
        x = torch.stack(rows).double()
        active = torch.cat([v for v, _ in current.values()])
        _, singular, vh = torch.linalg.svd(active.double(), full_matrices=False)
        basis = vh[singular > singular.max()*1e-8]
        residual = x - (x @ basis.T) @ basis
        rhs = x.new_zeros((len(rows), len(cols)))
        for i, t in enumerate(targets):
            rhs[i, cols.index(t)] = gaps[i]
        gram = residual @ residual.T + 1e-4*torch.eye(len(rows), device=x.device, dtype=x.dtype)
        delta = (residual.T @ torch.linalg.solve(gram, rhs)).to(w)
        original = w[:, cols]
        cap = .75 * original.norm()
        proposed = original + delta * (cap / delta.norm().clamp_min(1e-12)).clamp_max(1.)
        movement = float((proposed-original).norm())
        if (not 0 < movement <= float(cap)+1e-5
                or not torch.allclose(active @ original, active @ proposed, rtol=1e-6, atol=2e-6)):
            return 0, 0.
        records = {**self.old, **current}

        def gain(check):
            if (any((check[k][v > 0] < .5*v[v > 0]).any() for k, v in post.items())
                    or any((check[k] < post[k]-2e-6).any() for k in current)):
                return 0
            return sum(int(check[k].min() > 0) for k in lost)

        if not gain(_scores(self.loop, records, (cols, proposed))):
            return 0, 0.
        accepted = False
        try:
            w[:, cols] = proposed
            installed = _scores(self.loop, records)
            repaired = gain(installed)
            if not repaired:
                return 0, 0.
            post.update(installed)
            accepted = True
            return repaired, movement
        finally:
            if not accepted:
                w[:, cols] = original
