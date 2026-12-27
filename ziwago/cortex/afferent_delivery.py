"""Scoped, mass-conserving afferent delivery during silent speech windows.

This experiment never supplies currents to an FF-silent synapse. No neuron
equation or event gate changes. Only the already budgeted recovery ticks of
a non-plastic forward can opt in. Logs are write-only for the neural path.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import math
from contextvars import ContextVar

import torch


RULES = ("observe", "available", "compete", "cohort")
MODES = ("observe", "available", "compete", "arbor", "last-arbor", "last-cohort")
_session = ContextVar("speech_delivery_session", default=None)
_window = ContextVar("speech_delivery_window", default=None)


def _wide_redistribution(x, src, receivers, *, quadratic):
    """Exceptional rows only: normalize before summing/squaring.

    A row total need not fit the receiving dtype when each recipient does.
    Work in scaled FP64, then round individual conductances exactly once.
    Original non-donor cells are added directly, not scaled down and back.
    """
    src64 = src.double()
    receiver64 = receivers.double()
    src_max = src64.amax(dim=1, keepdim=True)
    receiver_max = receiver64.amax(dim=1, keepdim=True)
    unit_src = src64 / torch.where(src_max > 0, src_max, 1)
    unit_w = receiver64 / torch.where(receiver_max > 0, receiver_max, 1)
    if quadratic:
        unit_w = unit_w.square()
    denom = unit_w.sum(dim=1, keepdim=True)
    share = unit_w / torch.where(denom > 0, denom, 1)
    source_count = unit_src.sum(dim=1, keepdim=True)
    amount = (share * source_count) * src_max
    if x.dtype == torch.float64:
        # Even a normalized FP64 share may underflow while the actual amount
        # (large total times small share) is representable. Separate mantissa
        # and exponent so no intermediate fraction has to fit that range.
        r_m, r_e = torch.frexp(receiver64)
        max_m, max_e = torch.frexp(receiver_max)
        s_m, s_e = torch.frexp(src_max)
        p = 2 if quadratic else 1
        factor = (r_m / torch.where(max_m > 0, max_m, 1)).pow(p)
        mantissa, extra_e = torch.frexp(
            factor * s_m * (source_count / torch.where(denom > 0, denom, 1)))
        exponent = p * (r_e - max_e) + s_e + extra_e
        # PyTorch ldexp may itself form 2**e before multiplying. Keep each
        # stage's power representable; the first product is normal if nonzero.
        first = exponent.clamp(-1021, 1023)
        second = (exponent - first).clamp(-1021, 1023)
        amount = torch.ldexp(torch.ldexp(mantissa, first), second)
    proposal = (x.double() - src64) + amount
    result = torch.where(denom > 0, proposal, x.double()).to(x.dtype)
    if not bool(result.isfinite().all()):
        raise ValueError("Redistributed conductance is not representable as finite input dtype")
    return result


@torch.no_grad()
def redistribute_ff(ff, *, down, refractory, can_recover, wake, layers, mode,
                    cue_threshold=None):
    """Redistribute only sub-wake, energy-ready, down-phase FF within each layer."""
    if mode not in RULES:
        raise ValueError("Invalid afferent delivery mode")
    if mode == "cohort" and (cue_threshold is None or not math.isfinite(cue_threshold)
                             or cue_threshold <= 0):
        raise ValueError("Recovery requires a positive native cue threshold")
    if (ff.ndim != 2 or not ff.is_floating_point() or not torch.isfinite(ff).all()
            or (ff < 0).any()):
        raise ValueError("Expected finite nonnegative ff conductance")
    for mask in (down, refractory, can_recover, wake):
        if mask.dtype != torch.bool or mask.shape != ff.shape or mask.device != ff.device:
            raise ValueError("Incompatible cell mask")
    offset = 0
    for span in layers.values():
        if (not isinstance(span, slice) or span.step not in (None, 1)
                or span.start != offset or type(span.stop) is not int
                or not offset <= span.stop <= ff.shape[1]):
            raise ValueError("Layers must partition FF columns")
        offset = span.stop
    if offset != ff.shape[1]:
        raise ValueError("Incomplete cortical layers")
    result = ff.clone()
    if mode == "observe":
        return result
    ready = can_recover & ~refractory
    donor = ready & down & ~wake
    for span in layers.values():
        if span.start == span.stop:
            continue
        x = ff[:, span]
        src = torch.where(donor[:, span], x, 0)
        if mode == "available":
            receivers = torch.where((ready & ~down)[:, span], x, 0)
            weights = receivers
        elif mode == "cohort":
            # Capacity of this local FF pool in units of the native wake cue.
            # Ties stay together: no priority from the neuron's memory address.
            # Apical drive, somatic threshold and emitted events are untouched.
            width = src.shape[1]
            mass64 = src.double().sum(1,keepdim=True)
            ratio = mass64 / cue_threshold
            # A total outside FP64 can still represent fewer than width slots
            # when the cue itself is large. Divide first only for those rows.
            if bool((~mass64.isfinite()).any()):
                ratio = torch.where(mass64.isfinite(), ratio,
                                    (src.double() / cue_threshold).sum(1, keepdim=True))
            slots = ratio.floor().clamp(max=width)
            cutoff = src.sort(1, descending=True).values.gather(1, (slots.long()-1).clamp_min(0))
            receivers = torch.where((slots>0) & (src>=cutoff),src,0)
            weights = receivers
        else:
            receivers = src
            weights = src.square()
        denom = weights.sum(dim=1, keepdim=True)
        mass = src.sum(dim=1, keepdim=True)
        shares = weights / torch.where(denom > 0, denom, 1)
        normal = torch.where(denom > 0, (x - src) + mass * shares, x)
        # Keep the exact existing arithmetic for ordinary rows. Do not lose or
        # invent mass because a squared weight/row sum rounded to zero or inf.
        repair = (~denom.isfinite() | ~mass.isfinite()
                  | (~normal.isfinite()).any(dim=1, keepdim=True)
                  | ((weights > 0) & (shares < torch.finfo(src.dtype).tiny)).any(dim=1, keepdim=True))
        if mode == "compete":
            repair |= ((src > 0) & (weights < torch.finfo(src.dtype).tiny)).any(dim=1, keepdim=True)
        if bool(repair.any()):
            idx = repair[:, 0]
            normal[idx] = _wide_redistribution(x[idx], src[idx], receivers[idx],
                                                quadratic=mode == "compete")
        result[:, span] = normal
    return result


@contextmanager
def delivery_experiment(core, mode):
    """Scope an experiment to one core. No persistent or checkpointed switches."""
    if mode not in MODES or _session.get() is not None:
        raise ValueError("Invalid or nested delivery session")
    records = []
    binding = _session.set((core, mode, records))
    try:
        yield records
    finally:
        _session.reset(binding)


def recovery_window(core, attempt, learning, *, last=False):
    session = _session.get()
    if not attempt or session is None or core is not session[0]:
        return nullcontext()
    if learning is not False:
        raise ValueError("Delivery requires frozen cortical synapses")
    return _scope((*session, last))


@contextmanager
def _scope(session):
    marker = _window.set(session)
    try:
        yield
    finally:
        _window.reset(marker)


def current_delivery():
    return _window.get()


def route(column, session, ff, basal, apical, learn, *, tree=None):
    core, mode, records, last = session
    if learn or core.moe_cortex.columns.count(column) != 1:
        raise RuntimeError("Delivery outside its frozen cortex")
    pool = column.pyr
    if not pool.enable_elif_metabolic_gate:
        raise ValueError("No down-phase latch to observe")
    # Keep any signed cancellation by recurrent inhibition fixed. Only
    # positive FF that actually reaches the membrane can be transferred.
    include_tree = mode in ("arbor", "last-arbor", "last-cohort")
    if include_tree and tree is None:
        raise ValueError("Missing dendritic drive")
    if include_tree:
        ff = ff + tree
    if (basal.shape != ff.shape or apical.shape != ff.shape
            or basal.device != ff.device or apical.device != ff.device
            or not all(t.is_floating_point() and bool(t.isfinite().all())
                       for t in (ff, basal, apical))):
        raise ValueError("Delivery requires finite real per-cell conductance")
    available_ff = torch.minimum(ff, basal.clamp_min(0))
    down = pool.down_phase_mask
    wake = (basal.abs() + apical.abs()) >= pool.wake_cue_threshold
    eligible = pool.energy >= pool.theta_up_atp
    refractory = pool.refr > 0
    rule = mode
    if include_tree:
        rule = ("cohort" if mode == "last-cohort" else "compete") if mode == "arbor" or last else "observe"
    new = redistribute_ff(available_ff, down=down, refractory=refractory,
                          can_recover=eligible, wake=wake, layers=column.layer_slices, mode=rule,
                          cue_threshold=pool.wake_cue_threshold)
    delta = new - available_ff
    after = basal if rule == "observe" else basal + delta
    # Check the realized effective AMPA budget including recurrent cancellation.
    error = max(float((after[:, s].clamp_min(0).double().sum(1)
                       - basal[:, s].clamp_min(0).double().sum(1)).abs().max())
                for s in column.layer_slices.values())
    record = dict(tick=int(core.moe_cortex.global_clock_tick),
                  column=core.moe_cortex.columns.index(column),
                  tree_included=include_tree, rule=rule, final_window=last,
                  before=float(available_ff.double().sum()), after=float(new.double().sum()),
                  down_mass=float(available_ff[down].double().sum()),
                  open_mass=float(available_ff[~down & ~refractory & eligible].double().sum()),
                  moved=float(delta.abs().double().sum() / 2),
                  layer_error=error, down_count=int(down.sum()),
                  before_basal=float(basal.clamp_min(0).double().sum()),
                  after_basal=float(after.clamp_min(0).double().sum()),
                  native_wake=int((down & eligible & wake).sum()))
    if not all(math.isfinite(value) for value in record.values()
               if isinstance(value, float)):
        raise ValueError("Delivery receipt must be finite")
    records.append(record)
    return after, delta, down, record


def observe_result(pool, previous, record, out):
    counts = out.refractory_dwell_summary
    record.update(wakes=int((previous & ~pool.down_phase_mask).sum()),
                  above=counts["supra_count"], blocked=counts["refractory_blocked_supra_count"],
                  metabolic=counts["metabolic_blocked_supra_count"], spikes=int(out.s.count_nonzero()))
