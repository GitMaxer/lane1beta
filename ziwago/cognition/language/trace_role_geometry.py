"""External TRACE-FIRST SLL geometry, scoring and native-unit-column updates.

This module neither runs the organism nor claims that a reduced Mesh trace is
native. Callers must describe trace provenance and independently validate the
physical event gate. The role trace must be causally available on the *input*
side, never constructed from the next-token target or a validation answer.
No target/foil labels enter the feature assembly API.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from ziwago.cognition.language.sll_bulk_objective import _merge_centered_partition, _finite_diagnostic_mean

EPS = 1e-6
FEATURES = 516
MODES = frozenset(("normal", "disabled", "shuffled", "constant"))


def _finite_float(t, name):
    if not torch.is_tensor(t) or not t.is_floating_point() or not bool(torch.isfinite(t).all()):
        raise ValueError(f"{name} must be a finite floating tensor")


def _boolean(t, shape, device, name):
    if not torch.is_tensor(t) or t.dtype != torch.bool or t.shape != shape or t.device != device:
        raise ValueError(f"{name} must be boolean with shape {tuple(shape)} on the feature device")


def _positive_number(value, name, *, allow_zero=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or (value < 0 if allow_zero else value <= 0)):
        raise ValueError(f"Invalid {name}")


@dataclass(frozen=True)
class RoleTraceBatch:
    """Observed/externally modelled *causal* role input, not a supervised label.

    All prefixes must match the feature batch: ``eventful[...,]`` (native
    last_spike_nonzero), ``mesh_bins[...,ticks,256]`` and optionally
    ``role_trace[...,8,256]`` (or ``[...,2048]``). ``tick_valid`` identifies
    real rows before ragged padding; padding is ignored, never an extra tick.
    ``role_present`` permits mixed role/no-role examples. If absent, every
    row has a role iff ``role_trace`` exists. An explicit all-zero trace is
    still present and triggers the native context scaling.
    """

    mesh_bins: torch.Tensor
    eventful: torch.Tensor
    role_trace: torch.Tensor | None = None
    tick_valid: torch.Tensor | None = None
    role_present: torch.Tensor | None = None

    def validate(self, features):
        _finite_float(features, "features")
        if features.ndim < 1 or features.shape[-1] < FEATURES:
            raise ValueError("Expected native coincidence feature prefix of 516 coordinates")
        lead = features.shape[:-1]
        dev = features.device
        _boolean(self.eventful, lead, dev, "eventful")
        _finite_float(self.mesh_bins, "mesh_bins")
        if (self.mesh_bins.shape[:-2] != lead or self.mesh_bins.ndim != features.ndim + 1
                or self.mesh_bins.shape[-1] != 256 or self.mesh_bins.device != dev):
            raise ValueError("Expected mesh_bins[...,ticks,256] on feature device")
        if self.tick_valid is not None:
            _boolean(self.tick_valid, self.mesh_bins.shape[:-1], dev, "tick_valid")
        if self.role_present is not None:
            _boolean(self.role_present, lead, dev, "role_present")
        if self.role_trace is None:
            if self.role_present is not None and bool(self.role_present.any()):
                raise ValueError("A present role requires a role_trace")
        else:
            _finite_float(self.role_trace, "role_trace")
            if (self.role_trace.shape not in (lead + (8, 256), lead + (2048,))
                    or self.role_trace.device != dev or bool((self.role_trace < 0).any())):
                raise ValueError("Expected finite nonnegative native role trace[...,8,256] or [...,2048]")


def apply_native_role_gate(features: torch.Tensor, batch: RoleTraceBatch, *, mode="normal",
                           shuffle_indices=None, constant_features=None,
                           normalize_population=True) -> torch.Tensor:
    """Assemble post-Mesh SLL features without a new learnable output head.

    This is the final post-event stage of Coincidence SLL, not a replacement
    for its grounded_zone_trace or chronological raster/clock checks. Supply
    features *before* role replacement and final population normalization.
    Role gate: c=sum_blocks(trace)*mean(abs(mesh_bins)), normalize only when
    ||c||>1e-6, write [128:384], attenuate [0:128] by .25. A silent row is all
    zeros even with a nonzero trace; no binding is allowed in shuffled mode.
    Non-role coordinates and optional architecture extensions are preserved
    except for native population normalization and mode transformations.
    Validation is fail-closed, even for masked rows; no input is mutated.
    """
    if not isinstance(batch, RoleTraceBatch):
        raise ValueError("Use a typed RoleTraceBatch, not an arbitrary label dictionary")
    batch.validate(features)
    if mode not in MODES or type(normalize_population) is not bool:
        raise ValueError("Unknown mode or normalization setting")
    d = features.shape[-1]
    if mode != "shuffled" and shuffle_indices is not None:
        raise ValueError("shuffle_indices requires shuffled mode")
    if mode != "constant" and constant_features is not None:
        raise ValueError("constant_features requires constant mode")
    if mode == "disabled":
        return features * 0
    if mode == "constant":
        if constant_features is None:
            raise ValueError("Explicit receiver constant_features required")
        _finite_float(constant_features, "constant_features")
        if constant_features.shape != (d,) or constant_features.device != features.device:
            raise ValueError("constant_features must match receiver layout/device")
        result = constant_features.to(features).expand_as(features)
    else:
        first, binding, pop, tail = features.split((128, 256, 128, d - 512), dim=-1)
        if mode == "normal" and batch.role_trace is not None:
            role = batch.role_trace.to(features).reshape(features.shape[:-1] + (8, 256)).sum(dim=-2)
            bins = batch.mesh_bins.to(features)
            if batch.tick_valid is None:
                support = bins.abs().mean(-2) if bins.shape[-2] else torch.zeros_like(role)
            else:
                mask = batch.tick_valid.unsqueeze(-1)
                support = torch.where(mask, bins.abs(), torch.zeros_like(bins)).sum(-2)
                support = support / mask.sum(-2).clamp_min(1).to(features.dtype)
            c = role * support
            n = c.norm(dim=-1, keepdim=True)
            new_binding = torch.where(n > EPS, c / n.clamp_min(EPS), torch.zeros_like(c))
            present = (batch.role_present if batch.role_present is not None else torch.ones_like(batch.eventful))
            first = torch.where(present.unsqueeze(-1), first * .25, first)
            binding = torch.where(present.unsqueeze(-1), new_binding, binding)
        if normalize_population:
            n = pop.norm(dim=-1, keepdim=True)
            pop = torch.where(n > EPS, pop / n.clamp_min(EPS), pop)
        result = torch.cat((first, binding, pop, tail), dim=-1)
        if mode == "shuffled":
            if (not torch.is_tensor(shuffle_indices) or shuffle_indices.dtype != torch.long
                    or shuffle_indices.device != features.device or shuffle_indices.shape != (d,)
                    or not torch.equal(shuffle_indices.sort().values, torch.arange(d, device=features.device))):
                raise ValueError("Explicit receiver shuffle permutation required")
            result = result.index_select(-1, shuffle_indices)
    if not bool(torch.isfinite(result).all()):
        raise ValueError("Role geometry overflowed the feature dtype")
    return torch.where(batch.eventful.unsqueeze(-1), result, torch.zeros_like(result))


def _score_inputs(read, weight, targets, valid, eventful):
    _finite_float(read, "read")
    _finite_float(weight, "weight")
    if (read.ndim < 2 or weight.ndim != 2 or read.shape[-1] != weight.shape[0]
            or not read.shape[-1] or weight.shape[1] < 2 or weight.device != read.device):
        raise ValueError("Invalid read/projector geometry")
    lead = read.shape[:-1]
    if not torch.is_tensor(targets) or targets.shape != lead or targets.dtype != torch.long or targets.device != read.device:
        raise ValueError("targets must be native projector columns, matching the read batch")
    if valid is None:
        valid = torch.ones(lead, dtype=torch.bool, device=read.device)
    if eventful is None:
        eventful = torch.ones_like(valid)
    _boolean(valid, lead, read.device, "valid")
    _boolean(eventful, lead, read.device, "eventful")
    y = targets[valid]
    if bool(((y < 0) | (y >= weight.shape[1])).any()):
        raise ValueError("Scored targets lie outside native vocabulary")
    return valid, eventful


def role_geometry_loss(read, weight, targets, *, valid=None, eventful=None, scale=1.,
                       foils=None, foil_mask=None, margin=.1, margin_weight=0., chunk=4096):
    """Exact scaled full-vocabulary CE on valid eventful rows + raw role margin.

    Candidate foil column IDs [...,K] are supervision only, never masks for
    CE/inference. Masked padding can contain any integer. Non-event rows do
    not train a bias or fabricate language evidence. An entirely empty active
    subset gives an autograd-connected zero; caller must count and skip that
    optimizer step. Use raw_scaled_metrics for the full attempted denominator.
    `read` is already final `decoder_input(features)` with the native axis
    handling applied exactly once by caller. `scale` is optimizer-only.
    """
    valid, eventful = _score_inputs(read, weight, targets, valid, eventful)
    _positive_number(scale, "training scale")
    _positive_number(margin, "role margin", allow_zero=True)
    _positive_number(margin_weight, "margin weight", allow_zero=True)
    if type(chunk) is not int or chunk < 1:
        raise ValueError("Invalid chunk size")
    active = valid & eventful
    selected_foil = None
    if foils is not None:
        if (not torch.is_tensor(foils) or foils.shape[:-1] != targets.shape or foils.ndim != targets.ndim + 1
                or foils.dtype != torch.long or foils.device != read.device or not foils.shape[-1]):
            raise ValueError("Foils must be native column IDs with shape [...,K]")
        if foil_mask is None:
            foil_mask = torch.ones_like(foils, dtype=torch.bool)
        _boolean(foil_mask, foils.shape, read.device, "foil_mask")
        mask = foil_mask & valid.unsqueeze(-1)
        if bool(((foils[mask] < 0) | (foils[mask] >= weight.shape[1])).any()):
            raise ValueError("Valid foils lie outside native vocabulary")
        if bool(((foils == targets.unsqueeze(-1)) & mask).any()):
            raise ValueError("A true target cannot also be its negative foil")
        selected_foil = foil_mask[active]
    elif foil_mask is not None or margin_weight:
        raise ValueError("Foil mask/weighted margin requires explicit foils")
    if not bool(active.any()):
        # Avoid overflow in sum just to return a gradient-connected scalar.
        return read.reshape(-1)[:0].sum() + weight.reshape(-1)[:0].sum()
    x, y = read[active], targets[active]
    with torch.autocast(device_type=read.device.type, enabled=False):
        from ziwago.cognition.language.trace_dual_ce import _DualCE
        # _score_inputs and scalar checks already validated this fixed batch.
        # Avoid a redundant full-projector finite scan/synchronization.
        objective = _DualCE.apply(x.float(), weight.float(), y, float(scale), 0., chunk)
        if margin_weight and bool(selected_foil.any()):
            ids = torch.where(selected_foil, foils[active], torch.zeros_like(foils[active]))
            xf, wf = x.float(), weight.float()
            correct = (xf * wf.T[y]).sum(-1, keepdim=True)
            # [N,K,D] only for selected hard negatives, not all V.
            negative = (xf.unsqueeze(1) * wf.T[ids]).sum(-1)
            penalty = F.relu(margin - (correct - negative))
            objective = objective + margin_weight * penalty[selected_foil].mean()
    return objective


def native_nll_lower_bound(read_norm: torch.Tensor, vocabulary: int, max_column_norm=1.) -> torch.Tensor:
    """Raw CE lower bound, conditional on measured read and weight max norms.

    Each raw score lies in [-R*Wmax,+R*Wmax]. The bound applies per row; the
    extremal configuration need not be jointly attainable across examples.
    """
    _finite_float(read_norm, "read_norm")
    if bool((read_norm < 0).any()) or type(vocabulary) is not int or vocabulary < 2:
        raise ValueError("Invalid read norm or vocabulary")
    if torch.is_tensor(max_column_norm):
        _finite_float(max_column_norm, "max_column_norm")
        if (max_column_norm.ndim != 0 or max_column_norm.device != read_norm.device
                or bool(max_column_norm < 0)):
            raise ValueError("max_column_norm must be a nonnegative scalar on read_norm device")
    else:
        _positive_number(max_column_norm, "max_column_norm", allow_zero=True)
    work = read_norm.float() if read_norm.dtype in (torch.float16, torch.bfloat16) else read_norm
    return torch.logaddexp(torch.zeros_like(work), math.log(vocabulary - 1) - 2 * (work * max_column_norm))


def _geometry_norms(read, weight):
    """Preserve normal norm reductions; re-scale extreme finite rows/columns."""
    # The common path avoids a full FP64 copy of the native vocabulary.
    def norms(value, dim):
        norm=value.norm(dim=dim)
        fallback=(~torch.isfinite(norm))|(norm==0)
        if bool(fallback.any()):
            selected=(value[fallback] if dim==1 else value[:,fallback].T).double()
            scale=selected.abs().amax(dim=1,keepdim=True)
            safe_scale=torch.where(scale>0,scale,torch.ones_like(scale))
            fixed=(selected/safe_scale).norm(dim=1)*scale[:,0]
            norm=norm.double()
            norm[fallback]=fixed
        return norm
    return norms(read,1),norms(weight,0).max()


@torch.no_grad()
def raw_scaled_metrics(read, weight, targets, *, valid=None, eventful=None, scale=1., chunk=4096, rank_cache_bytes=64*1024*1024):
    """Chunked raw and scaled full-vocab evaluation, including silence.

    Silence is zero native evidence and contributes uniform CE but never
    top-1 correctness; rank and margin summarize only valid eventful rows.
    Ties are ranked by native column order (first winner), not optimism.
    A small exact rank cache is bounded by the explicit byte budget; larger
    cases replay chunk GEMMs. Scaling does not change the argmax.
    """
    valid, eventful = _score_inputs(read, weight, targets, valid, eventful)
    _positive_number(scale, "training scale")
    if type(chunk) is not int or chunk < 1:
        raise ValueError("Invalid chunk size")
    if type(rank_cache_bytes) is not int or rank_cache_bytes < 0:
        raise ValueError("Invalid rank cache byte budget")
    dtype = torch.float64 if read.dtype == torch.float64 or weight.dtype == torch.float64 else torch.float32
    from ziwago.cognition.language.trace_dual_ce import _scaled_difference
    if not torch.finfo(dtype).tiny<=scale<=torch.finfo(dtype).max:
        raise ValueError("Temperature outside working precision")
    x, y, observed = read[valid].to(dtype), targets[valid], eventful[valid]
    n, v = len(x), weight.shape[1]
    if not n:
        return dict(positions=0, eventful_positions=0, correct=0, mean_nll=None,
                    mean_scaled_nll=None, raw_nll_eventful=None, scaled_nll_eventful=None,
                    mean_rank_eventful=None, mean_margin_eventful=None, mean_raw_nll_floor=None)
    # Native non-events are exactly zero evidence, even if passed stale read.
    x = torch.where(observed.unsqueeze(-1), x, torch.zeros_like(x))
    cached_logits=[] if n*v*x.element_size()<=rank_cache_bytes else None
    with torch.autocast(device_type=read.device.type, enabled=False):
        raw_max = x.new_full((n,), -torch.inf)
        raw_logz = raw_max.clone()
        scaled_logz = raw_max.clone()
        best = raw_max.clone()
        best_negative = raw_max.clone()
        winner = torch.zeros(n, dtype=torch.long, device=read.device)
        chosen = x.new_zeros(n)
        # Choose targets from the same GEMMs as competitors to avoid false tie
        # differences caused by a separately reduced dot product.
        for start in range(0, v, chunk):
            end = min(start + chunk, v)
            logits = x @ weight[:, start:end].to(dtype)
            if cached_logits is not None:cached_logits.append(logits)
            if not bool(torch.isfinite(logits).all()):
                raise ValueError("Nonfinite raw logits")
            previous_max=raw_max
            raw_max, raw_logz = _merge_centered_partition(raw_max, raw_logz, logits)
            scaled_logz=torch.logaddexp(scaled_logz+_scaled_difference(previous_max,raw_max,scale),
                                        _scaled_difference(logits,raw_max[:,None],scale).logsumexp(-1))
            value, local_winner = logits.max(-1)
            better = value > best
            winner = torch.where(better, local_winner + start, winner)
            best = torch.maximum(best, value)
            inside = (y >= start) & (y < end)
            local = (y - start).clamp(0, end - start - 1)
            selected = logits.gather(1, local[:, None]).squeeze(1)
            chosen = torch.where(inside, selected, chosen)
            competing = logits.masked_fill(inside.unsqueeze(-1) & (torch.arange(start, end, device=x.device) == y[:, None]), -torch.inf)
            best_negative = torch.maximum(best_negative, competing.max(-1).values)
        rank = torch.ones_like(y)
        for k,start in enumerate(range(0, v, chunk)):
            end = min(start + chunk, v)
            logits = cached_logits[k] if cached_logits is not None else x @ weight[:, start:end].to(dtype)
            columns = torch.arange(start, end, device=x.device)
            ahead = (logits > chosen[:, None]) | ((logits == chosen[:, None]) & (columns < y[:, None]))
            rank += (ahead & (columns != y[:, None])).sum(-1)
        raw_nll = raw_logz - (chosen - raw_max)
        scaled_nll = scaled_logz - _scaled_difference(chosen,raw_max,scale)
        margin = chosen - best_negative
        if not bool(torch.isfinite(raw_nll).all() and torch.isfinite(scaled_nll).all() and torch.isfinite(margin).all()):
            raise ValueError("Unrepresentable raw/scaled NLL or margin")
        # A finite L2 norm may overflow through intermediate squaring.
        read_norm, weight_norm = _geometry_norms(x, weight.to(dtype))
        floor = native_nll_lower_bound(read_norm, v, weight_norm)
    def event_mean(value):
        return _finite_diagnostic_mean(value[observed].to(dtype)) if bool(observed.any()) else None
    return dict(positions=n, eventful_positions=int(observed.sum()),
                correct=int(((winner == y) & observed).sum()), mean_nll=_finite_diagnostic_mean(raw_nll),
                mean_scaled_nll=_finite_diagnostic_mean(scaled_nll), raw_nll_eventful=event_mean(raw_nll),
                scaled_nll_eventful=event_mean(scaled_nll), mean_rank_eventful=event_mean(rank),
                mean_margin_eventful=event_mean(margin),
                mean_raw_nll_floor=_finite_diagnostic_mean(floor))


@torch.no_grad()
def projector_tangent_step(weight, grad, *, learning_rate: float, mutable=None) -> torch.Tensor:
    """Return one external projected SGD step on native unit columns.

    The native zero columns and protected columns remain byte-identical.
    Newly registered tokens must be initialized via an explicit native
    registration operation; this method never wakes a zero output column.
    We project the Euclidean gradient into the tangent plane of SLL's sphere
    and retract by renormalization. No native learning rule is modified.
    """
    _finite_float(weight, "weight")
    _finite_float(grad, "grad")
    _positive_number(learning_rate, "learning rate")
    if (weight.ndim != 2 or grad.shape != weight.shape or grad.device != weight.device
            or not weight.numel()):
        raise ValueError("Invalid native projector/gradient")
    if mutable is None:
        mutable = torch.ones(weight.shape[1], dtype=torch.bool, device=weight.device)
    _boolean(mutable, weight.shape[1:], weight.device, "mutable")
    dtype = torch.float64 if weight.dtype == torch.float64 or grad.dtype == torch.float64 else torch.float32
    w, g = weight.to(dtype), grad.to(dtype)
    n = w.norm(dim=0)
    nonzero = n > 0
    if not torch.allclose(n[nonzero], torch.ones_like(n[nonzero]), rtol=2e-4, atol=2e-5):
        raise ValueError("Projector must already have native zero/unit column norms")
    active = mutable & nonzero
    # The usual fully initialized native vocabulary can avoid two advanced-
    # indexing gathers, a full clone and a scatter. Keep the masked route for
    # protected/zero/noncontiguous columns, which must be byte-identical.
    all_active=weight.is_contiguous() and grad.is_contiguous() and bool(active.all())
    result=None if all_active else weight.clone()
    if all_active or bool(active.any()):
        u=w/n if all_active else w[:,active]/n[active]
        g=g if all_active else g[:,active]
        tangent = g - u * (u * g).sum(0)
        step = u - learning_rate * tangent
        if not bool(torch.isfinite(step).all()):
            raise ValueError("Nonfinite tangent update")
        step_norm = step.norm(dim=0)
        if not bool(torch.isfinite(step_norm).all() and (step_norm > 0).all()):
            raise ValueError("Retraction norm failed")
        candidate = (step / step_norm).to(weight.dtype)
        if not torch.allclose(candidate.to(dtype).norm(dim=0), torch.ones_like(step_norm), rtol=2e-4, atol=2e-5):
            raise ValueError("Projector precision cannot represent native unit norm")
        if all_active:return candidate
        result[:, active] = candidate
    return result
