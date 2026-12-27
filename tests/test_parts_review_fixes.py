"""Regressions for readout-math, bank imprint, and regulator review findings."""
from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout


def _readout(d_dend=64, n_tokens=8):
    readout = DendriticPlateauMatrixReadout(d_vec=8, d_dend=d_dend, max_pos=8, seed=19)
    for token in range(n_tokens):
        readout._ensure_token_col(token)
    return readout


def _q():
    return F.normalize(torch.arange(1, 9, dtype=torch.float32), dim=0)


def test_sequence_imprint_registers_ca3_trace_and_marks_conflicts_ambiguous():
    readout = _readout()
    q = _q()
    vectors = [q.clone() for _ in range(4)]
    ids = [1, 2, 3, 4]
    readout.imprint_response_sequence(q, vectors, ids, stimulus_ids=[7, 8])

    assert readout.episode_trace_status(0) == "unique"
    assert readout.episode_trace(0) == ids

    readout.imprint_response_sequence(q, vectors, [1, 2, 5, 6], stimulus_ids=[7, 8])
    assert readout.episode_trace_status(0) == "ambiguous"
    assert readout.episode_trace(0) == []


def test_sequence_imprint_without_stimulus_uses_only_a_resolved_existing_pole():
    readout = _readout()
    q = _q()
    vectors = [q.clone() for _ in range(3)]
    readout.imprint_response_sequence(q, vectors, [1, 2, 3], stimulus_ids=[7])
    readout.imprint_response_sequence(q, vectors, [1, 2, 4])
    assert readout.episode_trace_status(0) == "ambiguous"


def test_batch_imprint_preserves_plasticity_statistics_with_semantic_aggregates():
    readout = _readout(d_dend=32, n_tokens=4)
    q = _q()
    calls = 0

    def fake_learn(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return {
            "readout_token_updates": 1,
            "readout_max_effective_gain": float(calls),
            "fisher_entries_added": 2,
            "fisher_proximal_applied": calls == 2,
            "fisher_proximal_max_displacement": 0.1 * calls,
            "mca_min_row_susceptibility": 0.9 - 0.1 * calls,
            "acl_min_gate": 0.8 - 0.1 * calls,
            "acl_mean_gate": 0.5 + 0.1 * calls,
            "dcc_min_plasticity": 0.7 - 0.1 * calls,
            "dcc_mean_plasticity": 0.4 + 0.2 * calls,
            "fisher_enabled": True,
            "mca_enabled": True,
            "acl_enabled": True,
            "dcc_enabled": True,
        }

    item = (q, [q.clone(), q.clone()], [1, 2], 1.0, [7], [1, 2])
    with patch.object(readout, "_learn_readout_token", side_effect=fake_learn):
        stats = readout.imprint_response_batch_vectorized([item])

    assert calls == 2
    assert stats["fisher_entries_added"] == 4
    assert stats["fisher_proximal_applied"] is True
    assert stats["fisher_proximal_max_displacement"] == pytest.approx(0.2)
    assert stats["mca_min_row_susceptibility"] == pytest.approx(0.7)
    assert stats["acl_min_gate"] == pytest.approx(0.6)
    assert stats["acl_mean_gate"] == pytest.approx(0.65)
    assert stats["dcc_min_plasticity"] == pytest.approx(0.5)
    assert stats["dcc_mean_plasticity"] == pytest.approx(0.7)
    assert stats["readout_max_effective_gain"] == 2.0
    assert stats["episode_trace_registrations"] == 1
    assert stats["episode_trace_conflicts"] == 0


def test_dcc_ticks_once_per_learning_token_with_acl_off_or_on():
    q = _q()
    d = torch.zeros(32)
    d[[0, 2, 9]] = torch.tensor([0.8, 0.5, 0.3])
    for acl_enabled in (False, True):
        readout = _readout(d_dend=32, n_tokens=4)
        readout.acl_enabled = acl_enabled
        readout.acl_tile_size = 8
        readout.dcc_enabled = True
        readout.fisher_anchor_enabled = False
        readout.mca_enabled = False
        for target in (0, 1, 2):
            readout._learn_readout_token(d, q, target, f_mod=1.0)
        torch.testing.assert_close(readout._dcc.age, torch.full((4,), 150.0))


def test_cortical_branch_profile_partitions_all_dendritic_rows():
    class ProbeReadout:
        d_dend = 10

        @staticmethod
        def compute_dendritic_plateau_state(*_args):
            return torch.ones(10)

    profile = ReadoutMath.compute_cortical_moe_branch_profile(
        ProbeReadout(), torch.ones(3), torch.ones(3), ["a", "b", "c"])
    recovered_rows = sum((value / 1.5) ** 2 for value in profile.values())
    assert recovered_rows == pytest.approx(10.0, abs=2e-4)
    assert ReadoutMath.compute_cortical_moe_branch_profile(
        ProbeReadout(), torch.ones(3), torch.empty(0), []) == {}


def test_readout_components_computes_active_rows_once_and_top_k_is_configurable():
    readout = _readout(d_dend=64, n_tokens=5)
    q = _q()
    d = torch.zeros(64)
    d[[1, 7, 23]] = torch.tensor([0.7, 0.5, 0.2])
    with patch("torch.nonzero", wraps=torch.nonzero) as nonzero:
        result = readout._readout_components(
            d, q, len(readout.col_to_tok),
            channel_mask={"readout_core": False, "readout_swr": False, "readout_bank": False})
    assert nonzero.call_count == 1
    assert readout.last_sparse_rows.tolist() == [1, 7, 23]
    assert result["dendritic"].shape == (5,)

    assert len(readout.predict_next_token_scores(q, q, q, 0, q, top_k=2)) == 2
    assert readout.predict_next_token_scores(q, q, q, 0, q, top_k=0) == {}


def test_ca3_salience_boost_telemetry_tracks_the_selected_multiplier():
    readout = _readout()
    q = _q()
    readout.w_ca3_attractors = q.unsqueeze(0).clone()
    readout.w_ca3_sdr = torch.zeros(1, 2048)
    readout.w_ca3_salience = torch.tensor([2.0])
    _, poles = readout.clean_up_stimulus_in_ca3_attractor(q)
    assert poles
    assert readout.last_consolidated_boost_applied is True

    readout.w_ca3_salience.fill_(1.0)
    _, poles = readout.clean_up_stimulus_in_ca3_attractor(q)
    assert poles
    assert readout.last_consolidated_boost_applied is False
    assert readout.last_top_pole_salience == 1.0

    readout.w_ca3_attractors = torch.empty(0, readout.d_vec)
    _, poles = readout.clean_up_stimulus_in_ca3_attractor(q)
    assert not poles
    assert readout.last_ca3_no_match is True
    assert readout.last_top_pole_idx == -1
    assert readout.last_top_pole_resonance == 0.0
    assert readout.last_top_pole_salience == 1.0
