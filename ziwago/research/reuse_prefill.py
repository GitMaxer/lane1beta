"""Opt-in V.14 acquisition: reuse the first *actual* native distribution.

The snapshot is taken before beam choice, never after the generated token.
No target is passed to the production observer; teacher labels are attached
only to real decoder-coordinate observations. No default runtime hooks.
"""
from __future__ import annotations
from contextlib import contextmanager
from functools import wraps
import torch

from .native_continual import (TrainingCapture, TRAIN_SPLITS, _validate_cases,
                              _native_prefill, feature_coordinates)
from .active_coverage import capture_with_cost
from .shared_probe import projector_binding
from ziwago.organism.trainer_handoff import data_sha256


@contextmanager
def _observe(core):
    name = '_language_token_distribution'
    native = getattr(core, name)
    had = name in vars(core)
    prior = vars(core).get(name)
    records = []
    first_state = []

    @wraps(native)
    def observed(q, prefix, pos, *args, **kwargs):
        start = core.chemistry.tick
        # All existing prefill/teacher calls use these default options.
        if args or set(kwargs) - {'use_tdr'} or kwargs.get('use_tdr', True) is not True:
            raise RuntimeError('unsupported native distribution options for reuse')
        result = native(q, prefix, pos, **kwargs)
        ids, logits, out, l5 = result
        end = core.chemistry.tick
        loop = core.spiking_language_loop
        frame_ids = [getattr(f, 'tick_id', None) for f in out.zone_event_frames]
        # Hash actual source-tagged frame tensors as well as native ledger
        # telemetry; equal spike counts alone are insufficient.
        frame_data = [dict(vars(f), chemistry=None if f.chemistry is None else vars(f.chemistry))
                      for f in out.zone_event_frames]
        frame_digest = data_sha256(frame_data)
        if (end <= start or frame_ids != list(range(start + 1, end + 1))
                or tuple(ids) != tuple(loop.token_ids) or logits.shape != (len(ids),)
                or not bool(torch.isfinite(logits).all()) or type(loop.last_spike_nonzero) is not bool):
            raise RuntimeError('invalid native distribution physical/score receipt')
        feature = None
        if loop.last_spike_nonzero:
            feature = loop.decoder_input(loop.last_features).detach().cpu().clone()
            if not bool(torch.isfinite(feature).all()) or not bool(feature.norm()):
                raise RuntimeError('invalid eventful native distribution feature')
        snapshot = core.export_runtime_state(reuse_tensors=True)
        digest = data_sha256(snapshot)
        if not records:
            first_state.append(snapshot)
        ledger = core.last_token_evidence_trace[-1]
        if ledger.get('position') != pos or ledger.get('prefix') != list(prefix):
            raise RuntimeError('native ledger position/prefix mismatch')
        records.append(dict(position=pos, prefix=list(prefix), query_sha256=data_sha256(q),
                            start_tick=start, end_tick=end, frame_ids=frame_ids,
                            feature=feature, feature_sha256=data_sha256(feature),
                            logits_sha256=data_sha256(logits), vocabulary=list(ids),
                            frame_sha256=frame_digest, ledger_frames_sha256=data_sha256(ledger['mesh_event_frames']),
                            l5_sha256=data_sha256(l5),
                            eventful=loop.last_spike_nonzero,
                            rng_sha256=data_sha256(snapshot['rng']), state_sha256=digest))
        return result

    setattr(core, name, observed)
    try:
        yield records, first_state
    finally:
        if had:
            setattr(core, name, prior)
        elif name in vars(core):
            delattr(core, name)


def _public(rows):
    return [{k: v for k, v in row.items() if k != 'feature'} for row in rows]


@torch.no_grad()
def capture_reused_sequence(core, case, *, query_preparation_mode='native', max_positions=None):
    """One production distribution plus genuine teacher continuation.

    Returns native TrainingCapture (ticks include all observed training rows,
    including reused first row) and disjoint actual acquisition debit. The
    Optional max_positions bounds native teacher work to an actual prefix,
    never synthesizing omitted observations. The
    free one-step's after-choice state is discarded in favour of the exact
    pre-choice snapshot. Failed capture refuses use; no silent approximation.
    """
    loop = core.spiking_language_loop
    vocab = tuple(loop.token_ids)
    _validate_cases((case,), core.eos_token_id, vocab, TRAIN_SPLITS)
    limit = len(case.target_ids) if max_positions is None else max_positions
    if type(limit) is not int or not 1 <= limit <= len(case.target_ids):
        raise ValueError('invalid native observation prefix length')
    before = data_sha256(core.export_runtime_state())
    binding, coords = projector_binding(loop), feature_coordinates(loop)
    with core.evaluation_context():
        with _observe(core) as (records, snapshots):
            entry = core.chemistry.tick
            q, _, fingerprint = _native_prefill(core, case.prompt, query_preparation_mode=query_preparation_mode)
            exit_tick = core.chemistry.tick
            if len(records) != 1 or len(snapshots) != 1:
                raise RuntimeError('expected exactly one production distribution')
            first = records[0]
            if first['position'] != 0 or first['prefix'] or first['query_sha256'] != data_sha256(q):
                raise RuntimeError('first distribution query/prefix mismatch')
            snapshot = snapshots.pop()
            if data_sha256(snapshot) != first['state_sha256']:
                raise RuntimeError('post-distribution snapshot mutated after beam choice')
            if not entry <= first['start_tick'] < first['end_tick'] <= exit_tick:
                raise RuntimeError('invalid production acquisition clock')
            core.load_runtime_state(snapshot, remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state(reuse_tensors=True)) != first['state_sha256']:
                raise RuntimeError('post-distribution snapshot failed exact restore')
            for pos in range(1, limit):
                core._language_token_distribution(q, list(case.target_ids[:pos]), pos, use_tdr=True)
            if len(records) != limit:
                raise RuntimeError('unexpected continuation distribution count')
            for pos, row in enumerate(records):
                if row['position'] != pos or row['prefix'] != list(case.target_ids[:pos]):
                    raise RuntimeError('teacher continuation prefix mismatch')
                if pos and row['start_tick'] != records[pos-1]['end_tick']:
                    raise RuntimeError('teacher continuation clock discontinuity')
            if projector_binding(core.spiking_language_loop) != binding or feature_coordinates(core.spiking_language_loop) != coords:
                raise RuntimeError('native projector or feature coordinates mutated')
    if data_sha256(core.export_runtime_state()) != before:
        raise RuntimeError('reused capture failed full owner rollback')
    rows = [(r['feature'], t) for r, t in zip(records, case.target_ids[:limit], strict=True) if r['eventful']]
    features = torch.stack([x for x, _ in rows]) if rows else torch.empty((0, loop.d_features), dtype=loop.w_projector.dtype)
    ticks = sum(r['end_tick']-r['start_tick'] for r in records)
    reused = first['end_tick']-first['start_tick']
    cost = dict(production_ticks=exit_tick-entry, prefill_ticks=first['start_tick']-entry,
                generation_tail_ticks=exit_tick-first['end_tick'], reused_ticks=reused,
                continuation_ticks=ticks-reused, physical_acquisition_ticks=exit_tick-entry+ticks-reused)
    receipt = TrainingCapture(case.case_id, case.family_id, case.split, fingerprint, vocab, coords,
                              features, torch.tensor([t for _, t in rows], dtype=torch.long),
                              len(records), ticks, len(records)-len(rows))
    return receipt, dict(cost=cost, positions=_public(records), rollback_sha256=before,
                         planned_positions=limit, omitted_positions=list(range(limit, len(case.target_ids))),
                         capture_sha256=data_sha256(vars(receipt)), release_permitted=False)


@torch.no_grad()
def compare_capture_paths(core, case, *, query_preparation_mode='native'):
    """Paired exact comparison, charging the oracle separately, never as savings."""
    with _observe(core) as (old_rows, _):
        baseline, old_cost = capture_with_cost(core, case, query_preparation_mode=query_preparation_mode)
    candidate, report = capture_reused_sequence(core, case, query_preparation_mode=query_preparation_mode)
    if len(old_rows) != len(case.target_ids)+1:
        raise RuntimeError('legacy acquisition did not observe one exploratory + all teacher positions')
    if _public(old_rows[:1]) != _public(old_rows[1:2]):
        raise RuntimeError('legacy exploratory and recomputed first distribution mismatch')
    if _public(old_rows[1:]) != report['positions']:
        raise RuntimeError('reused distribution trajectory differs from legacy teacher path')
    if data_sha256(vars(baseline)) != data_sha256(vars(candidate)):
        raise RuntimeError('reused TrainingCapture differs from legacy')
    if old_cost['physical_acquisition_ticks']-report['cost']['physical_acquisition_ticks'] != report['cost']['reused_ticks']:
        raise RuntimeError('acquisition debit does not match eliminated physical work')
    return baseline, candidate, {**report, 'baseline_cost':old_cost, 'capture_sha256':data_sha256(vars(candidate)),
                                  'exact_trajectory':True, 'exact_training_capture':True}
