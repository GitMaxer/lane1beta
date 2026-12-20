"""Opt-in single-pole query binding used by the V7 speech experiment.

The ordered residual reproduces the label-free V6 query representation. The
selection helper is pinned to the small V7 protocol and keeps preparation
input separate from the query pole used by the decoder.
"""
from __future__ import annotations

from math import isfinite
from typing import Callable

import numpy as np


ORDERED_BINDING_SEED = 20263800


def _unit_np(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(value))
    if value.shape != (64,) or not np.isfinite(value).all() or norm <= 1e-12:
        raise ValueError("invalid or degenerate 64D query vector")
    return value / norm


def _ordered_bind(token_vectors: np.ndarray, *, innovations=False) -> np.ndarray:
    """Match lab/ordered_context.py signed-permutation binding exactly."""
    vectors = np.asarray(token_vectors, dtype=float)
    if (vectors.ndim != 2 or vectors.shape[1] != 64 or len(vectors) == 0
            or not np.isfinite(vectors).all()):
        raise ValueError("expected a non-empty sequence of 64D BPE vectors")
    rng = np.random.default_rng(ORDERED_BINDING_SEED)
    permutation = rng.permutation(64)
    signs = rng.choice([-1.0, 1.0], 64)
    accumulator = np.zeros(64)
    for vector in vectors[::-1]:
        accumulator = accumulator[permutation] * signs + (vector if innovations else _unit_np(vector))
    return _unit_np(accumulator)


def fit_phase_map(core, prompts):
    """Learn a sensory reference from aligned input sequences alone.

    The compact experiment has one fixed-length teaching family. Neither
    response IDs nor the CA3 retrieval results are used to learn its phase.
    """
    import torch
    ids = [core.encode_text(prompt) for prompt in prompts]
    if len(ids) < 2 or not ids[0] or len({len(row) for row in ids}) != 1:
        raise ValueError("Phase calibration requires multiple equal-length BPE inputs")
    x = torch.stack([torch.stack([core.get_vec64(t) for t in row]) for row in ids])
    if x.shape[-1] != 64 or not torch.isfinite(x).all() or (x.norm(dim=-1) == 0).any():
        raise ValueError("Invalid training vectors")
    x = torch.nn.functional.normalize(x.detach().double().cpu(), dim=-1)
    center = x.mean(0)
    rms = (x - center).square().sum(-1).mean(0).sqrt()
    rms[(x == x[0]).all(-1).all(0)] = 0
    return validate_phase_map(dict(center=center, rms=rms))


def validate_phase_map(state):
    import torch
    if not isinstance(state,dict) or set(state) not in (
            {"center","rms"}, {"center","rms","alignment"}, {"center","rms","span_maps"},
            {"center","rms","alignment","context_sites"},
            {"center","rms","alignment","question_order"},
            {"center","rms","alignment","question_order","context_sites"},
            {"center","rms","alignment","span_maps"},
            {"center","rms","span_maps","span_widths"}):
        raise ValueError("Missing sensory phase calibration")
    center, rms = state["center"], state["rms"]
    if (not all(isinstance(v,torch.Tensor) and v.dtype==torch.float64 and torch.isfinite(v).all()
                for v in (center,rms)) or center.ndim != 2 or center.shape[1] != 64
            or rms.shape != center.shape[:1] or (rms<0).any() or not (rms>0).any()
            or not torch.allclose(center.square().sum(-1)+rms.square(), torch.ones_like(rms))):
        raise ValueError("Invalid or uninformative sensory phase calibration")
    result = {"center": center.detach().cpu().clone(), "rms": rms.detach().cpu().clone()}
    if "alignment" in state:
        from .role_alignment import validate_alignment
        mapping = validate_alignment(state["alignment"])
        ref = mapping["reference"]
        if len(ref) > len(rms) or any(t is None and not rms[i] for i,t in enumerate(ref)):
            raise ValueError("Roles must reach active sites of this phase calibration")
        result["alignment"] = mapping
        if "context_sites" in state:
            from .role_alignment import validate_context_sites
            result["context_sites"] = validate_context_sites(mapping,state["context_sites"])
        if "question_order" in state:
            from .role_alignment import validate_question_order
            order=validate_question_order(state["question_order"])
            delta=order["contrast"]
            if (delta.shape!=center[len(ref):].shape or
                    not torch.allclose(delta.norm(dim=1),rms[len(ref):]) or
                    not torch.allclose((delta*center[len(ref):]).sum(1),torch.zeros_like(rms[len(ref):]))):
                raise ValueError("Questions do not share the calibrated phase")
            result["question_order"]=order
    if "span_maps" in state:
        from .role_alignment import validate_span_alignment
        maps=state["span_maps"]
        if not isinstance(maps,list) or not maps:
            raise ValueError("Missing span maps")
        result["span_maps"]=[validate_span_alignment(m) for m in maps]
        if "span_widths" in state:
            widths=state["span_widths"]
            if not isinstance(widths,list) or len(widths)!=len(maps):
                raise ValueError("Missing sensory span widths")
            for sizes,m in zip(widths,maps,strict=True):
                if (not isinstance(sizes,list) or len(sizes)!=len(m["slots"])
                        or any(type(size) is not int or size<=0 for size in sizes)
                        or sum(sizes)+len(m["destination"])-len(sizes)>len(rms)):
                    raise ValueError("Span widths exceed the phase calibration")
            result["span_widths"]=[list(v) for v in widths]
    return result


def phase_innovations(token_vectors, phase):
    """Estimate a global shift by cross-correlation with the TRAIN mean.

    Fixed inputs still enter via the original CA3 pole. The ordered residual
    carries deviations at sites that varied during calibration. No padding
    vector counts as a sensory observation.
    """
    center, rms = phase["center"].numpy(), phase["rms"].numpy()
    x = np.stack([_unit_np(v) for v in token_vectors])
    affinity = center @ x.T
    offsets = range(1-len(center), len(x))
    best = max(offsets, key=lambda offset: (float(np.trace(affinity, offset=offset)),
                                            -abs(offset), -offset))
    start, stop = max(0, -best), min(len(center),len(x)-best)
    result = np.zeros_like(center)
    result[start:stop] = (x[start+best:stop+best]-center[start:stop])*rms[start:stop,None]
    return result,best


def prepare_ordered_residual_input(core, prompt: str, native, *, token_ids=None, phase=None,
                                   event_aligned=False):
    """Build the prompt-only V6 ordered input without transmitting it yet.

    Splitting construction from transmission lets the ``legacy`` arm preserve
    the previous order: native cortical preparation first, then transmission.
    """
    import torch

    ids = list(core.encode_text(prompt) if token_ids is None else token_ids)
    if not ids:
        raise ValueError("empty prompt has no ordered query representation")
    # Keep the original question for CA3, concepts, prompt history and
    # telemetry. Only the ordered sensory branch sees the transported sites.
    sensory_ids = ids
    if not event_aligned and phase is not None and ("alignment" in phase or "span_maps" in phase):
        from .role_alignment import transport_event
        sensory_ids = transport_event(ids, phase.get("span_maps", ()), alignment=phase.get("alignment"))
    token_vectors = torch.stack([core.get_vec64(int(token_id)).to(native)
                                 for token_id in sensory_ids], dim=0)
    if phase is not None and "question_order" in phase:
        from .role_alignment import question_phase
        token_vectors=question_phase(sensory_ids,token_vectors,phase)
    if phase is not None and "span_widths" in phase:
        from .role_alignment import align_span_vectors
        token_vectors=align_span_vectors(sensory_ids,token_vectors,phase["span_maps"],
                                         phase["span_widths"])
    values = token_vectors.detach().cpu().numpy()
    shift = None
    if phase is None:
        ordered = _ordered_bind(values)
    else:
        residual,shift = phase_innovations(values,phase)
        ordered = (_ordered_bind(residual, innovations=True) if np.any(residual)
                   else _ordered_bind(values))
    # V6 ordered_context uses raw=ordered for ordered_residual. Adding the
    # balanced lexical sum would silently switch to another V2 query mode.
    raw = torch.as_tensor(ordered, dtype=native.dtype, device=native.device)
    report = {
        "prompt_ids": ids,
        "sensory_ids": sensory_ids,
        "phase_input_length": len(token_vectors),
        "native_pole": native.detach().cpu().numpy().copy(),
        "ordered_pole": ordered.copy(),
        "ordered_input": ordered.copy(),
        "phase_shift": shift,
    }
    basis = getattr(core, "voice_detail_basis", None)
    if basis is not None and phase is not None:
        from .detail_trace import stage
        report["detail_input"] = stage(token_vectors, shift, basis)
        identity = getattr(core,"voice_identity_basis",None)
        if identity is not None:
            from .identity_field import stage as stage_pair
            detail=report["detail_input"]
            pair=stage_pair(token_vectors,shift,identity,detail[0].norm())
            report["detail_input"]=torch.cat((detail,pair))
    return raw, report


def finish_ordered_residual(core, native, raw, report=None):
    """Transmit the V6 ordered input once and combine it with the native pole."""
    import torch
    from torch.nn import functional as F

    transmitted = core._transmit_temporal_vector(
        raw.to(dtype=native.dtype, device=native.device))
    if (tuple(transmitted.shape) != (64,) or not bool(torch.isfinite(transmitted).all())
            or float(transmitted.norm()) <= 1e-12):
        raise ValueError("invalid temporally transmitted ordered context")
    chosen = F.normalize(F.normalize(native, dim=0) + F.normalize(transmitted, dim=0), dim=0)
    report = {} if report is None else report
    report["lexical_transmitted"] = transmitted.detach().cpu().numpy().copy()
    report["chosen_pole"] = chosen.detach().cpu().numpy().copy()
    return chosen, report


def build_ordered_residual(core, prompt: str, native, *, token_ids=None):
    """Convenience form of the exact V6 prompt-only ordered-residual route."""
    raw, report = prepare_ordered_residual_input(
        core, prompt, native, token_ids=token_ids)
    return finish_ordered_residual(core, native, raw, report)


def _unit_tensor(vector):
    length = float((vector * vector).sum().item()) ** 0.5
    if not isfinite(length) or length <= 1e-8:
        raise ValueError("invalid or degenerate query vector")
    return vector / length


def select_prep_pole(native, chosen, arm: str, roll: Callable):
    """Choose the single prep input; ``chosen`` remains the answer pole."""
    if tuple(native.shape) != (64,) or tuple(chosen.shape) != (64,):
        raise ValueError("expected two 64D query vectors")
    if arm == "legacy":
        return native
    if arm == "consistent":
        return chosen
    if arm != "angle_control":
        raise ValueError("unknown query-preparation arm")
    n, c = _unit_tensor(native), _unit_tensor(chosen)
    cosine = (n * c).sum()
    tangent = c - cosine * n
    radius = float((tangent * tangent).sum().item()) ** 0.5
    if radius <= 1e-6:
        return chosen
    rotated = roll(tangent, 32)
    orthogonal = rotated - (rotated * n).sum() * n
    return _unit_tensor(cosine * n + radius * _unit_tensor(orthogonal))


def prepare_one_pole(native, chosen, arm: str, roll: Callable,
                     prepare_sequence: Callable, **sequence_options):
    """Run the existing native two-tick prep once and return the chosen query."""
    prep = select_prep_pole(native, chosen, arm, roll)
    prepare_sequence(prep, [prep], **sequence_options)
    return chosen
