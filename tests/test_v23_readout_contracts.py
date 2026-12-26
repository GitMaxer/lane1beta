"""Targeted contracts for dendritic training/inference identity and evidence."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_v19_spiking_language import tiny_core
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14


def _unit(seed: int) -> torch.Tensor:
    return F.normalize(torch.randn(64, generator=torch.Generator().manual_seed(seed)), dim=0)


def test_training_writer_uses_shared_basal_prefix_key_builder():
    query = _unit(10)
    response_ids = [10, 11, 12, 13]
    response_vecs = [_unit(seed) for seed in (20, 21, 22, 23)]
    q_norm = F.normalize(query, dim=0)
    for writer in ("sequence", "batch"):
        readout = DendriticPlateauMatrixReadout(d_vec=64, d_dend=96, max_pos=8, seed=2)
        # The mocked imprint below returns an existing row; keep the address
        # physically present so this key-only test does not invent a pole.
        readout.w_ca3_attractors = q_norm.unsqueeze(0).clone()
        readout.w_ca3_sdr = torch.zeros(1, 2048)
        readout.w_ca3_salience = torch.ones(1)
        observed = []

        def capture_key(d_nmda, _q, _col, _f_mod, _aux=None):
            observed.append(d_nmda.clone())
            return {"readout_token_updates": 0, "bank_token_updates": 0}

        readout._learn_readout_token = capture_key
        with patch.object(ReadoutBanks, "_imprint_ca3_pole", return_value=0):
            if writer == "sequence":
                ReadoutBanks.imprint_response_sequence(
                    readout, query, response_vecs, response_ids, f_mod=1.0,
                    stimulus_ids=[10], response_content_ids=response_ids)
            else:
                ReadoutBanks.imprint_response_batch_vectorized(
                    readout,
                    [(query, response_vecs, response_ids, 1.0, [10], response_ids)],
                    memory_query_vecs=[query])

        assert len(observed) == len(response_ids), writer
        for pos, actual in enumerate(observed):
            (vp2, vp1, vc), h_prev, s_emitted = readout.basal_prefix_state(
                q_norm, response_vecs[:pos])
            expected = readout.compute_dendritic_plateau_state(
                vp2, vp1, vc, pos, q_norm, h_prev=h_prev, s_emitted=s_emitted)
            torch.testing.assert_close(actual, expected)
    (vp2, vp1, vc), h0, s0 = readout.basal_prefix_state(q_norm, [])
    assert torch.count_nonzero(vp2) == 0 and torch.count_nonzero(vp1) == 0
    torch.testing.assert_close(vc, q_norm)
    torch.testing.assert_close(h0, q_norm)
    torch.testing.assert_close(s0, q_norm)


def test_apical_cache_rechecks_same_query_after_episode_trace_conflict():
    organism = object.__new__(ZiwagoPureSynapticDialogueOrganismV14)
    readout = DendriticPlateauMatrixReadout(d_vec=64, d_dend=16, max_pos=8, seed=4)
    query = _unit(30)
    readout.w_ca3_attractors = query.unsqueeze(0).clone()
    readout.w_ca3_sdr = torch.zeros(1, 2048)
    readout.w_ca3_salience = torch.ones(1)
    readout.w_episode_trace = torch.full((1, 8), -1, dtype=torch.int32)
    readout.w_episode_trace[0, :2] = torch.tensor([10, 11], dtype=torch.int32)
    readout.w_episode_trace_len = torch.tensor([2], dtype=torch.int32)
    readout.resolve_episode_pole = lambda _query: (0, 0.99)
    organism.apical_feedback_enabled = True
    organism.dendritic_plateau_readout = readout
    organism._apical_episode_cache = None

    first = organism._language_apical_context(query)
    assert first["trace_status"] == "unique" and first["trace"] == [10, 11]
    assert readout.register_episode_trace(0, [20, 21]) == "ambiguous"

    second = organism._language_apical_context(query)
    assert second["trace_status"] == "ambiguous"
    assert second["trace"] == []


def test_score_context_is_silent_for_flat_evidence_but_uses_real_ranking():
    core = tiny_core()
    like = torch.zeros(64)
    token_ids = [10, 11, 12]
    for flat_scores in (torch.zeros(3), torch.full((3,), -2.0), torch.ones(3)):
        cue = core._language_score_context(token_ids, flat_scores, like)
        assert torch.count_nonzero(cue) == 0
    cue_from_dict = core._language_score_context({10: 0.5, 11: 0.5, 12: 0.5}, [], like)
    assert torch.count_nonzero(cue_from_dict) == 0

    ranked = core._language_score_context(token_ids, torch.tensor([2.0, 0.0, -1.0]), like)
    assert float(ranked.norm()) > 0.0


def test_basal_readout_channel_can_be_independently_ablated():
    readout = DendriticPlateauMatrixReadout(d_vec=64, d_dend=64, max_pos=8, seed=7)
    for token_id in (1, 2):
        readout._ensure_token_col(token_id)
    readout.w_dend_out[:, :2].fill_(1.0)
    q = _unit(44)
    d_nmda = torch.zeros(64)
    d_nmda[3] = 1.0

    enabled = readout._readout_components(d_nmda, q, 2)
    disabled = readout._readout_components(
        d_nmda, q, 2,
        channel_mask={"readout_basal": False, "readout_core": False,
                      "readout_swr": False, "readout_bank": False})

    assert torch.count_nonzero(enabled["dendritic"]) == 2
    assert torch.count_nonzero(disabled["dendritic"]) == 0


def test_learned_apical_swr_changes_only_the_pre_mesh_context_and_has_trace_fallback():
    core = tiny_core()
    readout = core.dendritic_plateau_readout
    for token_id in (10, 11):
        readout._ensure_token_col(token_id)
    q_vec = _unit(701)
    readout.w_ca3_attractors = q_vec.unsqueeze(0).clone()
    readout.w_swr_dend_out.zero_()
    code = readout.apical_episode_code(q_vec)
    readout.w_swr_dend_out[:, readout.tok_to_col[10]] = code
    core._language_apical_context = lambda _query: {
        "trace_status": "unique", "pole_idx": 0, "resonance": 0.8,
        "trace": [10, 11],
    }
    mesh_inputs = []
    core._transmit_temporal_vector = lambda value: (mesh_inputs.append(value.clone()) or value)
    core.spiking_language_loop.step = lambda _value, token_ids, **_kwargs: (
        torch.tensor([0.25, -0.25]),
        SimpleNamespace(combined_l5_drive=torch.zeros(1, 1, 128), dwell_telemetry={}),
    )
    core._language_conflict_signal = lambda _scores: 0.0
    shared = {
        "syntax_context": torch.zeros_like(q_vec),
        "ablation": {"ba44": True, "readout_basal": True,
                     "readout_core": True, "readout_bank": True},
        "episodic_votes": {}, "tdr_context_scores": {},
        "use_tdr_context": False, "include_auxiliary_heads": False,
        "output_token_ids": [10, 11],
    }

    learned, *_ = core._language_token_components(q_vec, [], 0, **shared)
    learned_input = mesh_inputs[-1]
    assert core._last_mesh_context["ca3_swr_status"] == "learned_swr_context"
    assert core._last_mesh_context["ca3_swr_score_span"] > 0.0
    assert set(learned) == {"mesh_decoder"}
    assert learned["mesh_decoder"].shape == (2,)

    swr_off = {**shared, "ablation": {**shared["ablation"], "readout_swr": True}}
    fallback, *_ = core._language_token_components(q_vec, [], 0, **swr_off)
    fallback_input = mesh_inputs[-1]
    assert core._last_mesh_context["ca3_swr_status"] == "trace_fallback_swr_ablated"
    assert float(torch.linalg.vector_norm(learned_input - fallback_input)) > 1e-5
    # The matrix affects the Mesh input only; the stubbed Mesh decoder remains
    # the sole token-score producer and keeps its output vocabulary unchanged.
    torch.testing.assert_close(learned["mesh_decoder"], fallback["mesh_decoder"])

    readout.w_swr_dend_out.zero_()
    flat_fallback, *_ = core._language_token_components(q_vec, [], 0, **shared)
    torch.testing.assert_close(mesh_inputs[-1], fallback_input)
    assert core._last_mesh_context["ca3_swr_status"] == (
        "trace_fallback_no_discriminative_scores")
    torch.testing.assert_close(flat_fallback["mesh_decoder"], fallback["mesh_decoder"])

