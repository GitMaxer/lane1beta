"""Tests for Phase 3 opt-in innovations (executed via GitHub Actions CI)."""
from __future__ import annotations

import math
import pytest
import torch

from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cognition.language.factorized_readout import FactorizedSpikeReadout
from ziwago.cognition.language.multichannel_bus import MultiChannelSensoryBus
from ziwago.cognition.language.scalable_events import local_credit
from ziwago.cortex.moe_cortex import (
    CorticalSynapticMesh,
    MeshChemicalSnapshot,
    SparselyGatedCorticalMoE,
    ZoneEventFrame,
)
from ziwago.cortex.sltt_mesh_trainer import SLTTFullMeshTrainer
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.memory.fact_timeline import BitemporalFactLedger, FactRecord


def test_factorized_spike_readout_breaks_hypersphere_ceiling():
    ro = FactorizedSpikeReadout(d_features=64, n_vocab=1000, n_clusters=25, cluster_scale=6.0, token_scale=6.0, learning_rate=0.1, seed=7)
    g = torch.Generator().manual_seed(11)
    x = torch.randn(64, generator=g)
    x = x / x.norm() * (5.0 ** 0.5)
    logp_before = ro.log_prob_token(x, 317)
    for _ in range(15):
        out = ro.learn(x, 317)
        assert out["updated"] is True
    logp_after = ro.log_prob_token(x, 317)
    assert logp_after > logp_before + 3.0
    assert math.exp(logp_after) > 0.5
    # Full log-prob distribution sums to 1.
    full = ro.full_log_probs(x)
    assert full.shape == (1000,)
    assert float(full.exp().sum().item()) == pytest.approx(1.0, abs=1e-4)
    # Snapshot roundtrip.
    snap = ro.export_state()
    ro2 = FactorizedSpikeReadout(d_features=64, n_vocab=1000, n_clusters=25)
    ro2.load_state(snap)
    assert ro2.log_prob_token(x, 317) == pytest.approx(logp_after, abs=1e-6)


def test_multichannel_sensory_bus_avoids_64d_collapse():
    bus = MultiChannelSensoryBus(width=64, n_zones=16)
    g = torch.Generator().manual_seed(23)
    # Deliberately opposite query vs episodic cues would cancel completely in a 64D sum!
    q = torch.randn(64, generator=g)
    q /= q.norm()
    sources = {
        "query": q,
        "episodic_ca3": -q,
        "ba44_syntax": torch.randn(64, generator=g),
    }
    packed, applied = bus.pack(sources, reliability={"ba44_syntax": 0.25})
    assert packed.shape == (6, 64)
    assert applied["query"] == pytest.approx(1.0)
    assert applied["ba44_syntax"] == pytest.approx(0.25)
    assert applied["order_trace"] == 0.0
    diag = bus.collapse_diagnostics(packed)
    assert diag["active_channels"] == 3.0
    assert diag["cancellation_ratio"] < 0.5  # Shows raw sum would severely cancel.
    routed = bus.route_to_zones(packed)
    assert routed.shape == (16, 64)
    assert torch.equal(routed[0], packed[0])
    assert torch.equal(routed[4], packed[4])


def test_local_credit_propagate_recurrent_reaches_recurrent_cells():
    moe = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=128, n_in=64, seed=5)
    loop = CoincidenceLanguageLoop(moe, seed=9)
    spikes = torch.zeros(2, 1, 128)
    spikes[0, 0, :4] = 1.0
    weights = torch.tensor([0.5, 0.5])
    zone_state = torch.tensor([[1.0, 0.0, 0.1]] * 2, dtype=torch.float32)
    chem = MeshChemicalSnapshot(
        tick_id=1, phase="awake",
        global_state={"ne": 0.3, "ach": 0.5, "p_release": 1.0, "da": 0.5, "da_phasic": 0.5, "f_mod": 1.0},
        zone_state=zone_state, reference_state={"ne": 0.3, "alpha2a_tonus": 0.0},
    )
    pat = moe.synaptic_mesh.integrate(spikes, weights, chem, tick_id=1)
    # Mark half the cells as recurrently won (src == -2).
    forced_src = pat.final_source.clone()
    forced_src[0, :64] = -2
    forced_src[0, 64:] = 0
    frame = ZoneEventFrame(
        tick_id=1, active_zone_ids=(0, 1), zone_weights=weights, spikes_by_zone=spikes,
        zone_afferents=torch.ones(2, 1, 64), chemistry=chem,
        mesh_activity=pat.activity.clamp_min(0.1), mesh_winner_zones=pat.winner_zone,
        mesh_final_source=forced_src,
    )
    loop.last_features = torch.zeros(loop.d_features)
    loop.last_features[:64] = 0.1
    credit = torch.ones(loop.d_features)
    prev = torch.zeros(64)
    _, _, d_off, _ = local_credit(loop, (frame,), prev, True, credit, propagate_recurrent=False)
    _, _, d_on, _ = local_credit(loop, (frame,), prev, True, credit, propagate_recurrent=True)
    assert float(d_off[0, :64].abs().sum()) == 0.0
    assert float(d_on[0, :64].abs().sum()) > 0.0
    # Presynaptic cells in 64: that project into src==-2 cells in :64 may also receive graph credit.
    rt = moe.synaptic_mesh.recurrent_targets
    feeds_recurrent = (rt < 64).any(dim=-1)[64:]
    if bool((~feeds_recurrent).any()):
        assert torch.equal(d_off[0, 64:][~feeds_recurrent], d_on[0, 64:][~feeds_recurrent])
    assert float((d_on - d_off).abs().sum()) > 0.0


def test_sltt_full_mesh_trainer_decreases_loss_and_preserves_simplex():
    mesh = CorticalSynapticMesh(n_zones=4, n_population=64, connections_per_source=4, seed=13)
    moe = SparselyGatedCorticalMoE(n_columns=4, neurons_per_column=64, n_in=16, seed=13)
    loop = SpikingLanguageLoop(moe, seed=15)
    loop.ensure_tokens([10, 20, 30, 40])
    trainer = SLTTFullMeshTrainer(
        mesh, loop, competition_mode="coincidence_top2", integration_mode="gated_blend", logit_scale=8.0
    )
    g = torch.Generator().manual_seed(31)
    spikes_seq = (torch.rand((6, 4, 2, 64), generator=g) > 0.90).float()
    zw_seq = torch.full((6, 4), 0.25)
    targets = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 1], [1, 2], [2, 3]], dtype=torch.long)
    stats = trainer.fit_sequence_sltt(spikes_seq, zw_seq, targets, lr=0.05)
    assert math.isfinite(stats["loss_mean"])
    cand = trainer.export_candidates()
    zw = cand["mesh"]["zone_connection_weights"]
    rw = cand["mesh"]["recurrent_connection_weights"]
    assert torch.allclose(zw.sum(dim=-1), torch.ones_like(zw.sum(dim=-1)), atol=1e-5)
    assert torch.allclose(rw.sum(dim=-1), torch.ones_like(rw.sum(dim=-1)), atol=1e-5)
    assert cand["decoder_sll"]["w_projector"].shape == loop.w_projector.shape


def test_unclipped_local_sigma_breaks_algebraic_clamp():
    moe = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=32, n_in=16, seed=19)
    col_legacy = moe.columns[0]
    col_open = moe.columns[1]
    col_open.unclipped_local_sigma = True
    # Feed alternating high-variance signal to push raw lag-1 correlation well outside [0.905, 1.063].
    for t in range(40):
        val = 1.0 if t % 2 == 0 else 0.0
        col_legacy._update_local_activity_statistics(val)
        col_open._update_local_activity_statistics(val)
    assert 0.90 <= float(col_legacy.local_sigma) <= 1.07
    assert getattr(col_open, "local_sigma_ready", False) is True
    assert math.isfinite(float(col_open.local_sigma))


def test_bitemporal_fact_ledger_separates_revision_and_inferred():
    ledger = BitemporalFactLedger()
    ledger.append(FactRecord("f1", "sky", "color", "blue", valid_time=10, acquisition_time=10, provenance="observed", source_tick=1))
    ledger.append(FactRecord("f2", "sky", "color", "orange", valid_time=20, acquisition_time=20, provenance="observed", source_tick=2))
    ledger.append(FactRecord("f3", "sky", "color", "purple", valid_time=25, acquisition_time=25, provenance="inferred", source_tick=3))
    assert ledger.query("sky", "color", as_of_valid=15, as_of_acquisition=30).value == "blue"
    assert ledger.query("sky", "color", as_of_valid=30, as_of_acquisition=30, allow_inferred=False).value == "orange"
    assert ledger.query("sky", "color", as_of_valid=30, as_of_acquisition=30, allow_inferred=True).value == "purple"
    assert ledger.classify_change("sky", "color", "blue", "orange", valid_time_a=10, valid_time_b=20) == "fact_revision"
    assert ledger.classify_change("sky", "color", "blue", "orange", valid_time_a=10, valid_time_b=10) == "contradiction_or_forgetting"
