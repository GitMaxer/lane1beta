"""Wave42: exact held-input CPU field factorization (research replay only).

The caller cannot provide a cache, a prepared field, or a live callback.
One cloned sealed owner; every held boundary executes the actual native
integrator first. Only the epoch-constant zonal/chemical field is cached.
Recurrent scatter, competition and both FP32 trace updates retain native
operation order on every dynamic tick. In the fixed-witness variant a
candidate fixed point needs a subsequent actual native witness before
trace-only replay; a disagreement aborts without exposing a partial owner.
"""
from dataclasses import dataclass, replace
import hashlib
import inspect
from pathlib import Path
from time import perf_counter_ns

import torch
from ziwago.cortex import moe_cortex as _native
from ziwago.cortex.moe_cortex import CorticalSynapticMesh, MeshPopulationPattern
from native_dual_time import _seal, _bits, _drives, _FRAME_TENSORS

# Exact reviewed source at Wave41 ec05c3e; changing any byte requires a
# deliberate requalification. This is a conservative research guard, not
# authentication of an arbitrary Python environment.
NATIVE_SOURCE_SHA256 = "782f9d260f5acc81bd7e17e514b2cd44c543c3f2f6ad307fbac036d5b2decb3b"
MAX_EDGE_CACHE_BYTES = 64*1024*1024
_INTEGRATE = CorticalSynapticMesh.integrate
_PROJECT = _native._project_zonal_events
_ELIGIBILITY = _native._zonal_winner_eligibility
_CODES = tuple((f.__code__, inspect.unwrap(f).__code__)
               for f in (_INTEGRATE, _PROJECT, _ELIGIBILITY))


def _source_guard():
    funcs = (CorticalSynapticMesh.integrate, _native._project_zonal_events,
             _native._zonal_winner_eligibility)
    if (funcs != (_INTEGRATE, _PROJECT, _ELIGIBILITY)
            or any(f.__code__ is not a or inspect.unwrap(f).__code__ is not b
                   for f, (a, b) in zip(funcs, _CODES))):
        raise ValueError("factorized native callable changed")
    path = Path(_native.__file__)
    if hashlib.sha256(path.read_bytes()).hexdigest() != NATIVE_SOURCE_SHA256:
        raise ValueError("factorized native source not qualified")
    if torch.get_num_threads() != 1:
        raise ValueError("factorized replay requires single-thread CPU")


@dataclass(frozen=True)
class _Field:
    winner_activity: torch.Tensor
    winner_zone: torch.Tensor
    local_gain: torch.Tensor
    ne_gain: torch.Tensor
    release: float
    retention: float
    clamped_spikes: torch.Tensor | None
    zone_ids: torch.Tensor | None
    zone_weights_expanded: torch.Tensor | None
    zone_drive: torch.Tensor | None
    silent_drive: torch.Tensor | None
    recurrent_weights_expanded: torch.Tensor
    recurrent_dest: torch.Tensor
    recurrent_scratch: torch.Tensor
    neg_one: torch.Tensor
    neg_two: torch.Tensor
    cache_bytes: int


def _prepare(state, held, boundary, edge_cache):
    """Private epoch field, after a real native boundary. No reuse across epochs."""
    z, n = state.n_zones, state.n_population
    device = held.spikes.device
    dtype = held.spikes.dtype
    # Match the native operations, including intermediate FP32 rounding.
    local_gain = (held.zone_state[:, 0].clamp(0.0, 1.0)
                  / (1.0 + (held.zone_state[:, 1].clamp_min(0.0) / 0.35).square()))
    ne_gain = torch.ones(z, device=device)
    release = max(0.0, min(2.0, float(held.p_release)))
    ach = max(0.0, min(2.0, float(held.ach)))
    retention = max(0.35, min(0.92, state.base_retention * (0.75 + 0.5 * ach)))
    projected = _PROJECT(held.spikes, state.zone_targets, state.zone_connection_weights,
                         state.connections_per_source, allow_sparse=False)
    qualified = (projected
                 * held.zone_weights.clamp_min(0.0).view(z, 1, 1)
                 * local_gain.view(z, 1, 1)
                 * ne_gain.view(z, 1, 1)
                 * release)
    winner_activity, winner_zone = qualified.max(dim=0)
    winner_zone = torch.where(winner_activity > 0.0, winner_zone, torch.full_like(winner_zone, -1))
    # Independent boundary observation checks the invariant source/chemistry
    # fields that the native public frame actually exposes.
    if (not torch.equal(winner_zone, boundary.winner_zone)
            or not _bits(local_gain, boundary.local_chemical_gain)
            or not _bits(ne_gain, boundary.ne_surprise_gain_by_zone)
            or release != boundary.global_release_gain or retention != boundary.recurrent_retention):
        raise RuntimeError("factorized static field disagrees with native boundary")
    clamped = zone_ids = zone_weights = zone_drive = silent_drive = None
    neg_one, neg_two = torch.full_like(winner_zone, -1), torch.full_like(winner_zone, -2)
    if edge_cache and 2*state.zone_connection_weights.numel()*state.zone_connection_weights.element_size() <= MAX_EDGE_CACHE_BYTES:
        # B=1 only. Native final_source is either the static winner zone
        # or a negative (recurrence/silence) tag. Compute BOTH exact
        # pre-reduced native tables, including the inactive signed-zero
        # arithmetic. Selecting the per-edge value does not reassociate
        # a product or assume that a zero mask produces a particular bit.
        zone_drive = _ELIGIBILITY(held.spikes, winner_zone, state.zone_targets,
                                  state.zone_connection_weights)
        silent_drive = _ELIGIBILITY(held.spikes, neg_one, state.zone_targets,
                                    state.zone_connection_weights)
    else:
        clamped = held.spikes.clamp(0.0, 1.0).unsqueeze(-1)
        zone_ids = torch.arange(z, device=device).view(1, z, 1, 1)
        zone_weights = state.zone_connection_weights.unsqueeze(1)
    recurrent_weights = state.recurrent_connection_weights.unsqueeze(0)
    dest = state.recurrent_targets.unsqueeze(0).expand(
        1, n, state.connections_per_source).reshape(1, -1)
    scratch = torch.zeros(1, n, device=device, dtype=dtype)
    # Retained NEW field/scratch storage only (owner graph views excluded).
    # Temporary preparation allocations and peak RSS are NOT measured.
    tensors = (winner_activity, winner_zone, local_gain, ne_gain, clamped,
               zone_ids, zone_drive, silent_drive, scratch, neg_one, neg_two)
    unique = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
              for t in tensors if t is not None}
    return _Field(winner_activity, winner_zone, local_gain, ne_gain, release, retention,
                  clamped, zone_ids, zone_weights, zone_drive, silent_drive,
                  recurrent_weights, dest, scratch,
                  neg_one, neg_two, sum(unique.values()))


def _step(state, held, field, tick, capture, plastic, *, recurrent_projection=None, ungated_zone_tables=False):
    if tick != state.last_tick_id + 1:
        raise RuntimeError("factorized clock")
    # SAME native scatter_add order. Scratch begins at +0 each tick.
    if recurrent_projection is None:
        recurrent_sources = state.population_state.unsqueeze(-1) * field.recurrent_weights_expanded
        recurrent_field = field.recurrent_scratch.zero_()
        recurrent_field.scatter_add_(1, field.recurrent_dest, recurrent_sources.reshape(1, -1))
    else:
        # Private Wave43 exact ordered projection (never available to a
        # replay caller). Wave42's original full scatter remains the default.
        recurrent_field = recurrent_projection
    recurrent_identity = 0.85 * state.population_state
    recurrent_graph = 0.15 * recurrent_field
    recurrent = field.retention * (recurrent_identity + recurrent_graph)
    recurrent_selected = recurrent > field.winner_activity
    activity = torch.maximum(field.winner_activity, recurrent).clamp(0.0, 2.0)
    final_source = torch.where(activity > 0.0,
                               torch.where(recurrent_selected, field.neg_two, field.winner_zone),
                               field.neg_one)

    # Either select from the two exact B=1 native tables, or preserve the
    # original masked product/mean. Never commute FP32 multiply order.
    if field.zone_drive is not None:
        # For one batch row the static winner tag is the only possible
        # nonnegative final_source. The actual current final_source
        # determines each contact independently; duplicates stay distinct.
        if ungated_zone_tables:
            # Wave43 holds all-on/all-off tables independent of the winner.
            zonal_won = final_source[0, state.zone_targets] == field.zone_ids
        else:
            zonal_won = final_source[0, state.zone_targets] >= 0
        selected_pre_post = torch.where(zonal_won, field.zone_drive, field.silent_drive)
    else:
        selected = (final_source[:, state.zone_targets] == field.zone_ids).permute(1, 0, 2, 3)
        contributions = (field.clamped_spikes * selected.to(held.spikes.dtype)
                         * field.zone_weights_expanded).contiguous()
        selected_pre_post = contributions.mean(dim=1)
    state.eligibility.mul_(0.85).add_(selected_pre_post).clamp_(0.0, 8.0)

    recurrent_post = activity[:, state.recurrent_targets]
    recurrent_pre = state.population_state.clamp(0.0, 1.0).unsqueeze(-1)
    recurrent_won = (final_source == -2)[:, state.recurrent_targets]
    recurrent_event = (
        recurrent_pre * recurrent_post * recurrent_won.to(held.spikes.dtype)
    ).mean(dim=0) * state.recurrent_connection_weights
    state.recurrent_eligibility.mul_(0.85).add_(recurrent_event).clamp_(0.0, 8.0)
    state.population_state = activity.detach().clone()
    state.last_tick_id = int(tick)
    state.total_steps += 1
    state.last_telemetry = {}
    if not capture:
        return None
    # Never publish views of the held field or live eligibility storage.
    return MeshPopulationPattern(
        tick_id=int(tick), activity=activity.detach().clone(),
        winner_zone=field.winner_zone.clone(), final_source=final_source.clone(),
        local_chemical_gain=field.local_gain.clone(), ne_surprise_gain_by_zone=field.ne_gain.clone(),
        global_release_gain=float(field.release), recurrent_retention=float(field.retention),
        telemetry={}, zonal_eligibility=state.eligibility.clone() if plastic else None,
        recurrent_eligibility=state.recurrent_eligibility.clone() if plastic else None)


@dataclass
class FactorizedReplay:
    owner: CorticalSynapticMesh
    frames: list
    native_calls: int
    factorized_calls: int
    trace_only_ticks: int
    prepared_fields: int
    prepared_edge_tables: int
    witness_checks: int
    verification_ticks: int
    cache_peak_bytes: int
    prepare_ns: int
    epoch_receipts: list
    native_source_sha256: str

    @property
    def zonal_projections(self):
        return self.native_calls + self.prepared_fields


@torch.no_grad()
def factorized_replay(owner, inputs, *, fixed_witness=False, edge_cache=True, capture=False, capture_ticks=None):
    """Explicit, single-thread CPU, B=1 sealed replay; not a trainer hook."""
    if type(fixed_witness) is not bool or type(edge_cache) is not bool or type(capture) is not bool:
        raise ValueError("factorized flags")
    # First apply the existing execution-mode and closed-owner seal.
    state, inputs = _seal(owner, inputs)
    _source_guard()
    if any(t.is_neg() or t.is_conj() for t in
           tuple(v for v in vars(state).values() if type(v) is torch.Tensor)
           + tuple(t for h in inputs for t in (h.spikes, h.zone_weights, h.zone_state))):
        raise ValueError("factorized noncanonical tensor view")
    if capture_ticks is not None and (not capture or type(capture_ticks) is not frozenset
            or any(type(t) is not int or not inputs[0].epoch.start <= t < inputs[-1].epoch.end
                   for t in capture_ticks)):
        raise ValueError("factorized capture clock")

    def plastic(t):
        return capture and (capture_ticks is None or t in capture_ticks)

    frames, receipts = [], []
    native = factored = trace = prepared = edge_tables = checks = verification = peak = prep_ns = 0
    initial_steps = state.total_steps
    for held in inputs:
        epoch = held.epoch
        field = None
        boundary = None
        verify_next = False
        admitted_at = None
        en = ef = ep = et = ec = ev = ee = 0
        # The field is strictly local to this epoch. No input equality
        # shortcut, cross-boundary lease, or external object identity key.
        for t in range(epoch.start, epoch.end):
            old = state.population_state
            was_verification = verify_next
            actual_native = t == epoch.start or was_verification
            if actual_native:
                out = state.integrate(held.spikes, held.zone_weights, held.snapshot(t), t,
                                      capture_eligibility=plastic(t))
                en += 1
                if t == epoch.start:
                    boundary = out
                if was_verification:
                    ev += 1
                    verify_next = False
                if capture:
                    frames.append(replace(out, telemetry=dict(out.telemetry)))
            else:
                if field is None:
                    start = perf_counter_ns()
                    field = _prepare(state, held, boundary, edge_cache)
                    prep_ns += perf_counter_ns()-start
                    ep += 1
                    et += 2 if field.zone_drive is not None else 0
                    peak = max(peak, field.cache_bytes)
                out = _step(state, held, field, t, capture, plastic(t))
                ef += 1
                if capture:
                    frames.append(out)
            remaining = epoch.end-t-1
            if not fixed_witness or remaining < 2:
                continue
            ec += 1
            exact = _bits(old, state.population_state)
            if was_verification and not exact:
                # Not safe to return a potentially divergent clone.
                raise RuntimeError("factorized fixed prediction failed native verification")
            if not exact:
                continue
            if not actual_native:
                # A candidate equality is never itself authority to omit
                # projections. Spend the NEXT real native logical tick.
                if remaining >= 3:
                    verify_next = True
                continue
            # Actual native witness at the boundary or verification tick.
            admitted_at = t
            zone, recurrent = _drives(state, held, out)
            for offset in range(1, remaining+1):
                state.eligibility.mul_(.85).add_(zone).clamp_(0., 8.)
                state.recurrent_eligibility.mul_(.85).add_(recurrent).clamp_(0., 8.)
                if capture:
                    frames.append(replace(out, tick_id=t+offset,
                                          **{name:getattr(out,name).clone() for name in _FRAME_TENSORS},
                                          telemetry=dict(out.telemetry),
                                          zonal_eligibility=state.eligibility.clone() if plastic(t+offset) else None,
                                          recurrent_eligibility=state.recurrent_eligibility.clone() if plastic(t+offset) else None))
            state.last_tick_id = epoch.end-1
            state.total_steps += remaining
            ee += remaining
            break
        assert en+ef+ee == epoch.ticks and ep <= 1 and en >= 1
        assert admitted_at is None or en >= 1
        native += en; factored += ef; trace += ee
        prepared += ep; edge_tables += et; checks += ec; verification += ev
        receipts.append(dict(start=epoch.start,end=epoch.end,admitted_at=admitted_at,
                             native_calls=en,factorized_calls=ef,trace_only_ticks=ee,
                             prepared_fields=ep,prepared_edge_tables=et,zonal_projections=en+ep,witness_checks=ec,
                             verification_ticks=ev,
                             edge_cache_fallback=bool(edge_cache and ep and not et),
                             cache_bytes=field.cache_bytes if field is not None else 0))
        # Explicitly release before starting the next epoch.
        del field, boundary
    assert state.total_steps == initial_steps+native+factored+trace
    assert state.last_tick_id == inputs[-1].epoch.end-1
    assert state.total_updates == owner.total_updates
    return FactorizedReplay(state,frames,native,factored,trace,prepared,edge_tables,checks,
                            verification,peak,prep_ns,receipts,NATIVE_SOURCE_SHA256)
