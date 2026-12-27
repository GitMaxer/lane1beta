"""Parity fixtures for query-local TDR and packed physical observation."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from ziwago.cognition.language import tdr
from ziwago.cognition.language.trace_capture import _frame_evidence, _frame_evidence_packed, _frame_evidence_reference
from ziwago.cortex.moe_cortex import export_runtime_tree, load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


def _loop(z=16, n=1024):
    return SimpleNamespace(moe_cortex=SimpleNamespace(n_columns=z), mesh_population_size=n)


def _frames(t, z=16, n=1024):
    gen = torch.Generator().manual_seed(971)
    frames = []
    for i in range(t):
        source = torch.randint(-2, z, (1, n), generator=gen)
        spikes = (torch.rand((z, 1, n), generator=gen) < .02).float()
        spikes[:, 0, 0] = 1.0  # guarantee same-zone support for arbitrary winners
        activity = torch.rand((1, n), generator=gen)
        if i % 5 == 0:
            source.fill_(-2)  # recurrence only, no cortical winner
        elif i % 7 == 0:
            source.fill_(-1)  # silence, no cortical winner
        # Physical Mesh sets -1 iff output activity is zero. Keep the synthetic
        # speed/parity fixture admissible under that actual native contract.
        activity.clamp_min_(torch.finfo(activity.dtype).tiny).masked_fill_(source == -1, 0)
        frames.append(SimpleNamespace(tick_id=i, mesh_final_source=source,
            spikes_by_zone=spikes, mesh_activity=activity))
    return frames


def _out(frames):
    return SimpleNamespace(zone_event_frames=frames)


@pytest.mark.parametrize('count', [1, 4, 16, 64, 65, 129])
def test_packed_frame_evidence_exact_order_and_flags(count):
    loop = _loop()
    frames = _frames(count)
    expected = _frame_evidence_reference(loop, _out(frames))
    observed = _frame_evidence_packed(loop, _out(frames))
    assert observed == expected
    assert observed[0] == tuple(range(count))
    assert all(type(v) is bool for flags in observed[1:] for v in flags)
    assert all(not w and not g for i, (w, g) in enumerate(zip(*observed[1:])) if i % 5 == 0 or i % 7 == 0)


def _result(fn, loop, frames):
    try:
        return fn(loop, _out(iter(frames)))
    except Exception as e:
        return type(e), str(e)


@pytest.mark.parametrize('defect', ['bad_tick', 'duplicate', 'negative_tick', 'bad_source_low',
    'bad_source_high', 'bad_source_dtype', 'source_shape', 'nan_spike', 'inf_spike',
    'nan_activity', 'inf_activity', 'negative_activity', 'no_grounding', 'no_evidence',
    'earlier_unsupported_later_invalid', 'bad_raster_shape', 'bad_activity_shape'])
def test_packed_error_order_matches_reference(defect):
    loop = _loop(z=2, n=8)
    frames = _frames(4, z=2, n=8)
    f = frames[1]
    if defect == 'bad_tick': f.tick_id = 1.0
    elif defect == 'duplicate': f.tick_id = 0
    elif defect == 'negative_tick': f.tick_id = -1
    elif defect == 'bad_source_low': f.mesh_final_source[0, 0] = -3
    elif defect == 'bad_source_high': f.mesh_final_source[0, 0] = 2
    elif defect == 'bad_source_dtype': f.mesh_final_source = f.mesh_final_source.float()
    elif defect == 'source_shape': f.mesh_final_source = f.mesh_final_source[0]
    elif defect == 'nan_spike': f.spikes_by_zone[0, 0, 0] = float('nan')
    elif defect == 'inf_spike': f.spikes_by_zone[0, 0, 0] = float('inf')
    elif defect == 'nan_activity': f.mesh_activity[0, 0] = float('nan')
    elif defect == 'inf_activity': f.mesh_activity[0, 0] = float('inf')
    elif defect == 'negative_activity': f.mesh_activity[0, 0] = -1
    elif defect in ('no_grounding', 'earlier_unsupported_later_invalid'):
        f.mesh_final_source[0, 0] = 0
        f.spikes_by_zone[0].zero_()
        if defect == 'earlier_unsupported_later_invalid': frames[2].mesh_final_source = None
    elif defect == 'no_evidence': frames = []
    elif defect == 'bad_raster_shape': f.spikes_by_zone = f.spikes_by_zone[:, 0]
    elif defect == 'bad_activity_shape': f.mesh_activity = f.mesh_activity[0]
    expected = _result(_frame_evidence_reference, loop, frames)
    assert expected[0] is ValueError
    assert _result(_frame_evidence_packed, loop, frames) == expected


def test_mixed_dtype_and_device_fallback_order():
    loop = _loop(z=2, n=8)
    frames = _frames(4, z=2, n=8)
    frames[2].mesh_final_source = frames[2].mesh_final_source.int()
    frames[2].spikes_by_zone = frames[2].spikes_by_zone.double()
    frames[3].mesh_activity = frames[3].mesh_activity.half()
    assert _result(_frame_evidence_packed, loop, frames) == _result(_frame_evidence_reference, loop, frames)
    # Meta is not supported as physical evidence; mixed per-frame devices are
    # rejected before data access. This exercises the device fallback on CPU.
    frames[1].mesh_activity = torch.empty((1, 8), device='meta')
    assert _result(_frame_evidence_packed, loop, frames) == _result(_frame_evidence_reference, loop, frames)


def test_noncontiguous_and_homogeneous_dtypes():
    loop = _loop(z=2, n=8)
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.bool, torch.int32):
        frames = _frames(4, z=2, n=8)
        for f in frames:
            f.spikes_by_zone = torch.stack((f.spikes_by_zone.to(dtype), f.spikes_by_zone.to(dtype)), -1)[..., 0]
            f.mesh_activity = f.mesh_activity.to(dtype)
            f.mesh_final_source = f.mesh_final_source.int()
        assert _result(_frame_evidence_packed, loop, frames) == _result(_frame_evidence_reference, loop, frames)


def test_packed_capture_is_explicit_opt_in():
    from ziwago.cognition.language import trace_capture as tc
    from test_trace_capture import _loop as native_loop, _out as native_out
    outputs = native_out()
    for enabled in (False, True):
        loop = native_loop()
        with patch.object(tc, '_frame_evidence_packed', wraps=tc._frame_evidence_packed) as spy:
            with tc.capture_native_observations(loop, packed_frame_evidence=enabled) as cap:
                loop.cortical_features(outputs)
            assert spy.call_count == int(enabled)
        row = cap.observations[0]
        assert row.tick_ids == (7, 8) and row.winning == (True, False) and row.grounded == (True, False)
        assert '_event_code' not in vars(loop) and 'cortical_features' not in vars(loop)
    with pytest.raises(ValueError, match='experimental packed frame'):
        with tc.capture_native_observations(native_loop(), packed_frame_evidence=1):
            pass


def test_real_native_frame_observation_and_state_hash():
    from test_v19_spiking_language import tiny_core
    core = tiny_core()
    loop = core.spiking_language_loop
    try:
        frames = []
        for _ in range(6):
            frames.extend(core.life.tick(core, torch.ones(64)).zone_event_frames)
        before = data_sha256(core.export_runtime_state())
        assert _frame_evidence_packed(loop, _out(frames)) == _frame_evidence_reference(loop, _out(frames))
        assert _frame_evidence(loop, _out(frames)) == _frame_evidence_reference(loop, _out(frames))
        assert before == data_sha256(core.export_runtime_state())
    finally:
        core.close()


class DenseSDREncoder:
    """Deterministic small-width, overlapping integer bins (large postings)."""
    def encode_token_id(self, token_id):
        sdr = torch.zeros(64)
        rid = int(token_id)
        sdr[[(rid * p + a) % 64 for p, a in ((1, 0), (3, 5), (7, 9), (11, 4), (13, 3), (17, 7), (19, 13), (23, 21))]] = 1
        return sdr

    def project_token_to_cortex(self, token_id):
        vec = torch.zeros(4)
        vec[int(token_id) % 4] = 1
        return vec


def _proposal_pair(index, ids, prefix, q, **kwargs):
    with patch.object(tdr, '_pool_a_rank', tdr._pool_a_reference):
        expected = index.propose(q, prefix, ids, **kwargs)
    observed = index.propose(q, prefix, ids, **kwargs)
    assert observed == expected  # every field and exact ordering of the full proposal
    return observed


def test_query_local_histogram_full_candidate_proposal_parity_and_invalidation():
    index = tdr.TokenCandidateIndex(DenseSDREncoder())
    ids = list(range(3050))
    prefix = list(range(24)) + [902101, 2, 2]
    index.ensure_vocab(ids)
    snapshot = export_runtime_tree(index, exclude=("encoder",))
    before = data_sha256(snapshot)
    assert sum(len(index._inverted.get(bit, ())) for bit in index._query_bits(prefix)) >= 4096
    with patch.object(np, 'bincount', wraps=np.bincount) as spy:
        for budget in (None, 0, 1, 12, 64, 128, len(ids)):
            for k in (0, 1, 16, 64, 128, len(ids)):
                _proposal_pair(index, ids, prefix, torch.ones(4), budget=budget, pool_a=k,
                    pool_b=7, pool_c=5, pool_c_scores={7: .25, 4: .25, 35: 2., -1: 5.},
                    pool_c_prior=.5, target_token=3030, reserved_tokens=(1, 2, 2, -1))
        assert spy.call_count > 0
    assert data_sha256(export_runtime_tree(index, exclude=("encoder",))) == before
    _proposal_pair(index, ids + [3050, 3051], prefix, torch.zeros(4), budget=128)
    reordered = list(reversed(ids))
    _proposal_pair(index, reordered, prefix, torch.ones(4), budget=128, pool_b=0)
    _proposal_pair(index, reordered[100:], prefix, torch.ones(4), budget=64, pool_b=0)
    restored = load_runtime_tree(index, snapshot)
    assert data_sha256(export_runtime_tree(restored, exclude=("encoder",))) == before
    _proposal_pair(restored, ids, prefix, torch.ones(4), budget=64)
    assert data_sha256(export_runtime_tree(restored, exclude=("encoder",))) == before
    _proposal_pair(restored, [], [], torch.zeros(4), budget=64)


def test_pool_a_cutoff_ties_and_repeated_postings():
    n = 4096
    inverted = {1: list(range(n)), 2: list(range(1, n, 2)), 3: [9, 9, 17, 17, 17]}
    for prefix in ([], [1], [1, 2], [1, 2, 3], [3]):
        for k in (0, 1, 2, 5, 64, n, n + 1):
            assert tdr._pool_a_rank(inverted, prefix, n, k) == tdr._pool_a_reference(inverted, prefix, n, k)


@pytest.mark.parametrize('width', [2, 8, 63, 512, 2048])
def test_pool_b_ties_follow_stable_native_column_order(width):
    gen = torch.Generator().manual_seed(9876)
    for sims in (torch.zeros(width), torch.randint(-4, 5, (width,), generator=gen).float(),
                 torch.randn(width, generator=gen)):
        for k in sorted({1, min(5, width), min(64, width), width}):
            expected = torch.argsort(sims, descending=True, stable=True)[:k].tolist()
            assert tdr._pool_b_rank(sims, k) == expected


def test_pool_b_native_tie_deterministic_full_proposal():
    index = tdr.TokenCandidateIndex(DenseSDREncoder())
    ids = [8, 3, 7, 11, 0, 15, 2, 6]
    q = torch.tensor([0., 0., 0., 1.])
    one = index.propose(q, [], ids, pool_a=0, pool_b=1, budget=1)
    assert one.cols == [1] and one.tokens == [3]
    three = index.propose(q, [], ids, pool_a=0, pool_b=3, budget=3)
    assert three.cols == [1, 2, 3] and three.tokens == [3, 7, 11]
    assert three.report['context_scores'] == {3: 1., 7: .5, 11: 1./3.}
