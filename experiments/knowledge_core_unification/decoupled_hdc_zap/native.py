"""Experimental parallel HKB-to-dendrite reader for an exclusively owned Flat.

This scope is intentionally outside ziwago's pinned native package.  It never
changes CA3 queries, selections, episodes, mesh candidate IDs, decoder weights
or logits after the mesh.  Existing 64D dendritic operations are called on each
64D transport tile separately.  Independent nonlinear plateau evidence stays
separate per hypothesis until a confidence-gated pre-mesh evidence read.

The tiles are a compatibility interface, NOT an assertion that detached HMT
coordinates share the learned native cortical coordinate chart. No labels,
answer strings or output tokens may enter the side path. No production flag.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from hashlib import sha256
from time import perf_counter_ns
from typing import Callable

import numpy as np


def digest(value):
    """Hash typed shapes and owned contiguous bytes, including tile order."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().contiguous().numpy()
    v = np.ascontiguousarray(value)
    h = sha256()
    h.update(str(v.dtype).encode()); h.update(str(v.shape).encode()); h.update(v.tobytes())
    return h.hexdigest()


def _frozen32(x):
    a = np.ascontiguousarray(x, dtype=np.float32)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        raise ValueError("finite nonempty 1D payload required")
    return np.frombuffer(a.tobytes(), dtype=np.float32)


@dataclass(frozen=True)
class BranchPacket:
    record_id: str
    zone: int
    score: float
    payload: np.ndarray

    def __post_init__(self):
        if not isinstance(self.record_id, str) or not self.record_id:
            raise ValueError("record identity required")
        if isinstance(self.zone, bool) or not isinstance(self.zone, int) or self.zone < 0:
            raise ValueError("invalid logical HKB zone")
        if not np.isfinite(self.score):
            raise ValueError("finite hypothesis resonance required")
        p = _frozen32(self.payload)
        if p.size % 64 or p.size > 512:
            raise ValueError("fixed 64D tile transport, up to 512D per record")
        object.__setattr__(self, "payload", p)


@dataclass(frozen=True)
class PacketSet:
    """Separate hypothesis transport; all weights are read-side only."""
    knowledge_id: str
    packets: tuple[BranchPacket, ...]
    active: tuple[int, ...] = ()
    weights: tuple[float, ...] = ()
    operator_calls: int = 0
    budget: int = 0
    chemistry: tuple[float, ...] = ()
    event_id: str | None = None
    previous_event: str | None = None

    def __post_init__(self):
        p = tuple(self.packets)
        if not self.knowledge_id or len(p) > 2:
            raise ValueError("explicit identity and bounded at most two hypotheses")
        if len(set(x.record_id for x in p)) != len(p):
            raise ValueError("duplicate independent hypothesis")
        if p and len(set(x.payload.size for x in p)) != 1:
            raise ValueError("equal record widths required")
        if any(self.weights and (not np.isfinite(w) or not 0 <= w <= 1) for w in self.weights):
            raise ValueError("invalid activation weights")
        object.__setattr__(self, "packets", p)


def transport(panel: PacketSet, *, early_mix=False):
    """No lossy mixing in the main route; equal-work early-collapse control.

    Return a tuple of `(packet, tiles)` entries. The collapsed control repeats
    the very same averaged tile in every original slot (same native pass
    count), intentionally destroying independent role/hypothesis identities.
    No trained map, target, lexical score, or native state is read here.
    """
    entries = tuple((p, p.payload.reshape(-1, 64)) for p in panel.packets)
    if not early_mix or not entries:
        return entries
    whole = np.concatenate([t for _, t in entries], axis=0).mean(axis=0, dtype=np.float64).astype(np.float32)
    return tuple((p, np.broadcast_to(whole, t.shape)) for p, t in entries)


def select_hypothesis(panel: PacketSet, margin=.025):
    """Evidence-only competition BEFORE reading any dendritic output.

    Ties/ambiguity refuse the extra cue. Distinct contexts are never combined
    in the accepted path. Raw resonance scores can be negative, so do not
    convert by unconstrained softmax or interpret as calibrated probability.
    """
    if not 0 <= margin < 1:
        raise ValueError("invalid ambiguity margin")
    p = sorted(panel.packets, key=lambda x: (-x.score, x.record_id))
    if not p or p[0].score <= 0:
        return None, "no_positive_hypothesis"
    if len(p) > 1 and p[0].score - p[1].score < margin:
        return None, "ambiguous_hypotheses"
    return p[0].record_id, "selected"


def _bounded_delta(base, branch, gain):
    """Bound the centered readout perturbation by actual baseline evidence.

    Do not generate any signal from a zero or constant stock readout. A read
    can change its upstream context but may never create synthetic mesh logits.
    """
    import torch
    if not 0 <= gain <= .25:
        raise ValueError("gain outside diagnostic trust region")
    b = base - base.mean(); a = branch - branch.mean()
    delta = a - b
    denom = torch.linalg.vector_norm(delta)
    cap = gain * torch.linalg.vector_norm(b)
    if float(denom) <= 1e-12 or float(cap) <= 1e-12:
        return torch.zeros_like(base)
    return delta * torch.minimum(torch.ones_like(cap), cap / denom)


@dataclass
class Trace:
    ca3: list
    queries: list
    readout: list
    provider_ns: list
    branch_ns: list
    physical: list

    @classmethod
    def empty(cls):
        return cls([], [], [], [], [], [])


@contextmanager
def scoped_native_readout(owner, provider: Callable | None, trace: Trace, *,
                          enabled=False, early_mix=False, disposable=False, gain=.20):
    """Observe native CA3 and add independent post-CA3 evidence (explicit opt-in).

    The class-level scope is installed only for the exact paused disposable
    Flat instance. It restores methods on exceptions. It cannot safely share
    the owner with concurrent execution; the caller owns strict rollback of
    evaluation and external provider state. Unknown/unregistered queries and
    no-CA3 preparation never receive a candidate.

    provider(prompt, native_post_ca3_query, owner) -> PacketSet | None.
    It may inspect prompt-only sensory geometry, current native recurrence and
    chemistry; it must not read expected responses or output token IDs.
    """
    import torch
    import torch.nn.functional as F
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
    if not isinstance(owner, ZiwagoPureSynapticDialogueOrganismV14) or disposable is not True:
        raise ValueError("exclusive actual disposable Flat required")
    if type(enabled) is not bool or type(early_mix) is not bool or not 0 <= gain <= .25:
        raise ValueError("explicit opt-in and bounded gain required")
    if enabled and not callable(provider):
        raise ValueError("HKB provider required")
    C = type(owner); ro = owner.dendritic_plateau_readout; R = type(ro)
    prepare0 = C._prepare_language_query
    clean0 = R.clean_up_stimulus_in_ca3_attractor
    predict0 = R.predict_next_token_logits
    components0 = C._language_token_components
    context = {"prompt": None, "preparing": False, "qualified": False, "ca3": (), "in_token": False}

    @wraps(clean0)
    def clean(self, q_raw, *a, **kw):
        # Never pass a modified input to CA3 or change its native result.
        original = clean0(self, q_raw, *a, **kw)
        if self is owner.dendritic_plateau_readout and context["preparing"]:
            record = dict(prompt=context["prompt"], raw=digest(q_raw), ca3=digest(original[0]),
                          pole=int(self.last_top_pole_idx), resonance=float(self.last_top_pole_resonance),
                          no_match=bool(self.last_ca3_no_match), tick=int(owner.chemistry.tick))
            trace.ca3.append(record)
        return original

    @wraps(prepare0)
    def prepare(self, prompt, *a, **kw):
        if self is not owner:
            return prepare0(self, prompt, *a, **kw)
        context.update(prompt=prompt.strip(), qualified=False, preparing=True, ca3=())
        start = len(trace.ca3)
        try:
            original = prepare0(self, prompt, *a, **kw)
        finally:
            context["preparing"] = False
        rows = trace.ca3[start:]
        context["ca3"] = tuple(r["ca3"] for r in rows)
        context["qualified"] = bool(rows)
        trace.queries.append(dict(prompt=context["prompt"], raw=[r["raw"] for r in rows],
                                  ca3=list(context["ca3"]), tick=int(owner.chemistry.tick),
                                  qualified=context["qualified"]))
        return original

    @wraps(predict0)
    def predict(self, v_prev2, v_prev1, v_cur, pos_idx, q_vec, candidate_cols=None, *,
                h_prev=None, s_emitted=None, channel_mask=None):
        # The authoritative baseline is always evaluated first and retained.
        base = predict0(self, v_prev2, v_prev1, v_cur, pos_idx, q_vec, candidate_cols,
                        h_prev=h_prev, s_emitted=s_emitted, channel_mask=channel_mask)
        if (self is not owner.dendritic_plateau_readout or not context["qualified"]
                or context["preparing"] or not context["in_token"]):
            return base
        item = dict(prompt=context["prompt"], position=int(pos_idx), tick=int(owner.chemistry.tick),
                    post_ca3_query=digest(q_vec), ca3=list(context["ca3"]), base=digest(base),
                    effective=digest(base), paths=[], passes=0, delta=0., status="stock")
        trace.readout.append(item)
        # Require a meaningful native output context. No target is admitted.
        if not enabled:
            return base
        if base.numel() <= 1:
            item["status"] = "no_native_readout_context"
            return base
        begin = perf_counter_ns()
        panel = provider(context["prompt"], q_vec.detach().clone(), owner)
        trace.provider_ns.append(perf_counter_ns()-begin)
        if panel is None:
            item["status"] = "unregistered_input"
            return base
        if not isinstance(panel, PacketSet):
            raise TypeError("provider must return PacketSet")
        item.update(knowledge_id=panel.knowledge_id, active=list(panel.active), weights=list(panel.weights),
                    operator_calls=panel.operator_calls, budget=panel.budget,
                    chemistry=list(panel.chemistry), event_id=panel.event_id, previous_event=panel.previous_event)
        winner, status = select_hypothesis(panel)
        item["status"] = status
        item["winner"] = winner
        # All nonzero tiles are routed separately in the main path, including
        # the nonwinning hypothesis for localization. Equal-work control uses
        # identical branch count even though its representation is collapsed.
        entries = transport(panel, early_mix=early_mix)
        sparse_before = self.last_sparse_rows.clone()
        merged = None
        begin = perf_counter_ns()
        try:
            with torch.no_grad():
                for packet, tiles in entries:
                    logits = []; tile_rows = []; tile_amplitudes=[]
                    for tile_index, tile in enumerate(tiles):
                        # Keep padded/inactive tile slots truly inactive in both arms.
                        amplitude=float(np.linalg.norm(packet.payload.reshape(-1, 64)[tile_index].astype(np.float64)))
                        if amplitude <= 1e-12:
                            continue
                        # Keep 64D CA3-derived lag/wave inputs fixed; do NOT
                        # substitute the query, alter the CA3 pole or run ticks.
                        cue = torch.as_tensor(np.array(tile, copy=True), device=q_vec.device, dtype=q_vec.dtype)
                        q = F.normalize(cue, dim=0)
                        d = self.compute_dendritic_plateau_state(v_prev2, v_prev1, v_cur, pos_idx, q,
                                                               h_prev=h_prev, s_emitted=s_emitted)
                        # Preserve stock hemisphere/episodic address ownership:
                        # all native bank/SWR selection uses the CA3-derived
                        # q_vec, never the detached HKB geometry.
                        parts = self._readout_components(d, F.normalize(q_vec, dim=0), len(self.col_to_tok),
                                                         candidate_cols, channel_mask=channel_mask)
                        s = sum(parts.values())
                        if s.shape != base.shape or not torch.isfinite(s).all():
                            raise ValueError("nonfinite or misaligned native evidence")
                        logits.append(s)
                        tile_amplitudes.append(amplitude)
                        tile_rows.append(dict(tile=digest(tile), amplitude=amplitude, plateau=digest(d), score=digest(s),
                                              active_rows=int(torch.count_nonzero(d)), score_values=s.detach().cpu().tolist()))
                        item["passes"] += 1
                    # Integrate only the subregions of the SAME hypothesis,
                    # at their already nonlinear dendritic evidence output.
                    # Different hypotheses remain distinct even diagnostically.
                    if not logits:
                        continue
                    amps = base.new_tensor(tile_amplitudes)
                    pooled = (torch.stack(logits)* (amps/amps.sum()).unsqueeze(1)).sum(0)
                    item["paths"].append(dict(record=packet.record_id, zone=packet.zone, resonance=float(packet.score),
                                             payload_sha=digest(packet.payload), tiles=tile_rows,
                                             evidence=digest(pooled), evidence_values=pooled.detach().cpu().tolist()))
                    if packet.record_id == winner:
                        merged = pooled
        finally:
            # last_sparse_rows is native baseline telemetry, not HKB ownership.
            self.last_sparse_rows = sparse_before
        trace.branch_ns.append(perf_counter_ns()-begin)
        if merged is None:
            return base
        delta = _bounded_delta(base, merged, gain * min(1., max(0., next(p.score for p in panel.packets if p.record_id == winner))))
        effective = base + delta
        item.update(delta=float(delta.norm()), effective=digest(effective),
                    baseline_centered_norm=float((base-base.mean()).norm()))
        return effective

    @wraps(components0)
    def components(self, q_vec, prefix, pos, *a, **kw):
        if self is not owner:
            return components0(self, q_vec, prefix, pos, *a, **kw)
        start = int(owner.chemistry.tick)
        t0 = perf_counter_ns()
        context["in_token"] = True
        try:
            original = components0(self, q_vec, prefix, pos, *a, **kw)
        finally:
            context["in_token"] = False
        elapsed = perf_counter_ns()-t0
        _, out, _, vocab = original
        frames = tuple(out.zone_event_frames)
        counts = np.zeros(owner.moe_cortex.n_columns, dtype=np.int64)
        observations = []
        source_counts = np.zeros_like(counts)
        for f in frames:
            spikes = f.spikes_by_zone.detach().cpu().contiguous().numpy()
            counts += np.count_nonzero(spikes, axis=(1, 2))
            if f.mesh_final_source is not None:
                tags = f.mesh_final_source.detach().cpu().contiguous().numpy()
                source_counts += np.array([np.count_nonzero(tags == z) for z in range(len(counts))])
            observations.append(dict(tick=int(f.tick_id), spikes=digest(spikes),
                                     final_source=(digest(f.mesh_final_source) if f.mesh_final_source is not None else None)))
        end = int(owner.chemistry.tick)
        trace.physical.append(dict(prompt=context["prompt"], position=int(pos), tick_start=start,
                                   tick_end=end, ticks=end-start, elapsed_ns=elapsed,
                                   frames=observations, zone_spikes=counts.tolist(), mesh_final_zone_counts=source_counts.tolist(),
                                   mesh_event=bool(owner.spiking_language_loop.last_spike_nonzero),
                                   presented=(digest(out.presented_input) if hasattr(out, "presented_input") else None),
                                   vocabulary=list(map(int, vocab))))
        return original

    C._prepare_language_query = prepare
    C._language_token_components = components
    R.clean_up_stimulus_in_ca3_attractor = clean
    R.predict_next_token_logits = predict
    try:
        yield trace
    finally:
        C._prepare_language_query = prepare0
        C._language_token_components = components0
        R.clean_up_stimulus_in_ca3_attractor = clean0
        R.predict_next_token_logits = predict0
