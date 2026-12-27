"""Targeted verification for Phase 1 lane1beta opt-in improvements."""
from __future__ import annotations

import math
import pytest
import torch
import torch.nn.functional as F

from ziwago.chemistry.volume import VolumeTransmission
from ziwago.cortex.moe_cortex import (
    CorticalSynapticMesh,
    MeshChemicalSnapshot,
    SparselyGatedCorticalMoE,
    ZoneEventFrame,
)
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.organism.trainer_handoff import physics_core_sha256, runtime_source_sha256, source_partition_manifest


def _make_mesh_frame(moe: SparselyGatedCorticalMoE, tick_id: int,
                     spikes_by_zone: torch.Tensor, router_input: torch.Tensor,
                     *, ne: float = 0.3, ach: float = 0.5, ne_ref: float = 0.3):
    z = moe.n_columns
    zone_weights = torch.full((z,), 1.0 / z)
    zone_state = torch.tensor([[1.0, 0.0, 0.1]] * z, dtype=torch.float32)
    chem = MeshChemicalSnapshot(
        tick_id=tick_id,
        phase="awake",
        global_state={"ne": ne, "ach": ach, "p_release": 1.0, "da": 0.5, "da_phasic": 0.5, "f_mod": 1.0},
        zone_state=zone_state,
        reference_state={"ne": ne_ref, "alpha2a_tonus": 0.0},
    )
    pattern = moe.synaptic_mesh.integrate(
        spikes_by_zone=spikes_by_zone,
        zone_weights=zone_weights,
        chemistry=chem,
        tick_id=tick_id,
        capture_eligibility=True,
    )
    return ZoneEventFrame(
        tick_id=tick_id,
        active_zone_ids=tuple(range(z)),
        zone_weights=zone_weights,
        spikes_by_zone=spikes_by_zone,
        chemistry=chem,
        mesh_activity=pattern.activity,
        mesh_winner_zones=pattern.winner_zone,
        mesh_final_source=pattern.final_source,
        mesh_zonal_eligibility=pattern.zonal_eligibility,
        mesh_recurrent_eligibility=pattern.recurrent_eligibility,
        router_input=router_input,
    )


class _DummyOut:
    def __init__(self, frame: ZoneEventFrame, active_ids, gating_weights):
        self.zone_event_frames = (frame,)
        self.active_expert_ids = list(active_ids)
        self.gating_weights = gating_weights
        self.mesh_activity = frame.mesh_activity
        self.language_onset = True


def test_logit_scale_and_causal_ne_ach_gain():
    moe = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=32, n_in=16, seed=7)
    base_loop = SpikingLanguageLoop(moe, seed=11)
    scaled_loop = SpikingLanguageLoop(moe, seed=11, logit_scale=8.0, adaptive_logit_scale_enabled=True)
    scaled_loop.ensure_tokens([10, 20, 30])
    base_loop.ensure_tokens([10, 20, 30])
    scaled_loop.w_projector.copy_(base_loop.w_projector)

    spikes = torch.zeros(2, 1, 32)
    spikes[0, 0, :4] = 1.0
    frame_nominal = _make_mesh_frame(moe, 1, spikes, torch.randn(1, 16), ne=0.3, ach=0.5, ne_ref=0.3)
    out_nominal = _DummyOut(frame_nominal, [0, 1], frame_nominal.zone_weights)

    s_base = base_loop.predict(out_nominal, base_loop.token_ids)
    s_nominal = scaled_loop.predict(out_nominal, scaled_loop.token_ids)
    assert torch.allclose(s_nominal, s_base * 8.0, rtol=1e-5, atol=1e-6)

    # Fixed-weight causal intervention: raising NE and ACh sharpens logits.
    s_high = scaled_loop.predict(out_nominal, scaled_loop.token_ids, modulators={"ne": 1.2, "ne_baseline": 0.3, "ach": 1.0})
    s_low = scaled_loop.predict(out_nominal, scaled_loop.token_ids, modulators={"ne": 0.05, "ne_baseline": 0.3, "ach": 0.0})
    assert s_high.norm() > s_nominal.norm() > s_low.norm()
    # Consume receipt with mismatched callers' modulators: must still use exact predict scale.
    receipt = scaled_loop.learn(out_nominal, 10, scaled_loop.token_ids, modulators={"ach": 0.5, "da": 0.5})
    assert receipt["updated"] is True
    assert math.isfinite(receipt["loss"])

    # Invalid controls are rejected loudly.
    with pytest.raises(ValueError):
        SpikingLanguageLoop(moe, logit_scale=0.0)
    with pytest.raises(ValueError):
        SpikingLanguageLoop(moe, logit_scale=float("nan"))
    with pytest.raises(TypeError):
        SpikingLanguageLoop(moe, adaptive_logit_scale_enabled=1)  # type: ignore[arg-type]


def test_batched_mesh_vector_projection_matches_per_tick():
    moe = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=32, n_in=16, seed=3)
    loop = SpikingLanguageLoop(moe, seed=5)
    frames = []
    for t in range(1, 7):
        s = torch.zeros(2, 1, 32)
        s[t % 2, 0, t:t + 5] = 1.0
        frames.append(_make_mesh_frame(moe, t, s, torch.zeros(1, 16)))
    out = _DummyOut(frames[-1], [0, 1], frames[-1].zone_weights)
    out.zone_event_frames = tuple(frames)

    got = loop.cortical_features(out)
    ticks = loop.last_mesh_population_ticks
    ref_vectors = torch.stack([ticks[i] @ loop.mesh_vector_encoder for i in range(len(frames))], dim=0)
    ref_bins = F.adaptive_avg_pool1d(ref_vectors.transpose(0, 1).unsqueeze(0), loop.temporal_bins).squeeze(0).transpose(0, 1).contiguous()
    assert torch.allclose(loop.last_mesh_vector_bins, ref_bins, rtol=1e-5, atol=1e-6)
    assert got.shape == (loop.d_features,) and torch.isfinite(got).all()


def test_zone_addressed_router_credit_differentiates_zones():
    moe = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=32, n_in=16, seed=13)
    loop = SpikingLanguageLoop(moe, seed=17, router_credit_mode="zone_addressed")
    loop.router_credit_enabled = True
    loop.router_credit_lr = 0.05

    spikes = torch.zeros(2, 1, 32)
    spikes[0, 0, 0:8] = 1.0
    # Zone 1 is silent on this tick: must NOT receive fabricated router credit.
    x = torch.ones(1, 16)
    frame = _make_mesh_frame(moe, 1, spikes, x)
    w_before = moe.w_router.clone()
    credit = torch.linspace(-1.0, 1.0, 32).unsqueeze(0)
    # Force positive net credit specifically at zone 0's targets.
    targets0 = moe.synaptic_mesh.zone_targets[0, 0:8].reshape(-1)
    credit.zero_()
    credit[0, targets0] = 1.0
    receipt = loop._apply_router_credit((frame,), credit, 1.0)
    assert receipt["rows_updated"] == 1
    assert any(s.startswith("silent_zone:") for s in receipt["skipped"])
    assert not torch.equal(moe.w_router[0], w_before[0])
    assert torch.equal(moe.w_router[1], w_before[1])

    # Orthogonal zero-mean credit still updates active zone in zone_addressed mode.
    loop_mean = SpikingLanguageLoop(moe, seed=17, router_credit_mode="mean")
    loop_mean.router_credit_enabled = True
    unique_targets0 = sorted(set(targets0.tolist()))
    half = min(len(unique_targets0), 32 - len(unique_targets0))
    pos_idx = unique_targets0[:half]
    neg_idx = [i for i in range(32) if i not in set(unique_targets0)][:half]
    credit_zero_mean = torch.zeros(1, 32)
    credit_zero_mean[0, pos_idx] = 1.0
    credit_zero_mean[0, neg_idx] = -1.0
    assert abs(float(credit_zero_mean.mean())) < 1e-6
    r_mean = loop_mean._apply_router_credit((frame,), credit_zero_mean, 1.0)
    r_zone = loop._apply_router_credit((frame,), credit_zero_mean, 1.0)
    assert r_mean["rows_updated"] == 0
    assert r_zone["rows_updated"] == 1


def test_mesh_nonstructural_update_modes_prevent_row_deadlock():
    # Setup: row 0 has 4 active edges [0.25]*4, edge 0 pushed deeply negative.
    def run_mode(mode: str):
        mesh = CorticalSynapticMesh(n_zones=1, n_population=16, connections_per_source=4,
                                    seed=1, learning_rate=0.5, nonstructural_update_mode=mode,
                                    min_active_edge_weight=1e-3)
        # Keep slot 3 vacant to verify zero slots are NEVER revived.
        mesh.zone_connection_weights[0, 0] = torch.tensor([0.4, 0.3, 0.3, 0.0])
        mesh.eligibility[0, 0] = torch.tensor([2.0, 0.5, 0.5, 2.0])
        credit = torch.zeros(16)
        credit[mesh.zone_targets[0, 0, 0]] = -5.0  # drives slot 0 below 0 in additive mode
        credit[mesh.zone_targets[0, 0, 1]] = +2.0
        before = mesh.zone_connection_weights[0, 0].clone()
        mesh.learn(credit, dopamine=1.0)
        return before, mesh.zone_connection_weights[0, 0].clone()

    b_rej, a_rej = run_mode("row_reject")
    assert torch.equal(a_rej, b_rej)  # Legacy freezes entire row.

    b_exp, a_exp = run_mode("exponentiated")
    assert a_exp[3] == 0.0  # Vacant slot remains strictly zero.
    assert (a_exp[:3] > 0.0).all()
    assert torch.isclose(a_exp.sum(), torch.tensor(1.0), atol=1e-6)
    assert a_exp[1] > b_exp[1] and a_exp[0] < b_exp[0]

    b_flr, a_flr = run_mode("simplex_floor")
    assert a_flr[3] == 0.0
    assert (a_flr[:3] >= 1e-3 - 1e-7).all()
    assert torch.isclose(a_flr.sum(), torch.tensor(1.0), atol=1e-6)
    assert a_flr[1] > b_flr[1]


def test_mesh_direct_index_matches_expand_gather():
    mesh = CorticalSynapticMesh(n_zones=4, n_population=64, connections_per_source=4, seed=21)
    credit = torch.randn(64)
    ref_z = credit.view(1, 1, 64).expand(4, 64, 64).gather(2, mesh.zone_targets)
    ref_r = credit.view(1, 64).expand(64, 64).gather(1, mesh.recurrent_targets)
    assert torch.equal(credit[mesh.zone_targets], ref_z)
    assert torch.equal(credit[mesh.recurrent_targets], ref_r)


def test_encoder_rmsprop_stabilizes_and_restores_legacy():
    moe = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=32, n_in=16, seed=9)
    loop_rms = SpikingLanguageLoop(moe, seed=23, learning_rate=0.5, encoder_optimizer="rmsprop")
    loop_rms.ensure_tokens([1, 2, 3, 4])
    spikes = torch.zeros(2, 1, 32)
    spikes[0, 0, :6] = 1.0
    frame = _make_mesh_frame(moe, 1, spikes, torch.ones(1, 16))
    out = _DummyOut(frame, [0, 1], frame.zone_weights)
    loop_rms.predict(out, loop_rms.token_ids)
    receipt = loop_rms.learn(out, 1, loop_rms.token_ids)
    assert receipt["updated"] is True
    assert loop_rms._temporal_rms_state is not None
    assert loop_rms._mesh_vector_rms_state is not None
    assert torch.isfinite(loop_rms.temporal_encoder).all()
    assert torch.isfinite(loop_rms.mesh_vector_encoder).all()

    # Legacy checkpoint omitting new fields still restores cleanly.
    snap = loop_rms.export_state_dict()
    for k in ("logit_scale", "adaptive_logit_scale_enabled", "router_credit_mode", "encoder_optimizer"):
        snap.pop(k, None)
    fresh = SpikingLanguageLoop(moe, seed=23)
    fresh.load_state_dict(snap)
    assert fresh.logit_scale == 1.0
    assert fresh.adaptive_logit_scale_enabled is False
    assert fresh.router_credit_mode == "mean"
    assert fresh.encoder_optimizer == "sgd"


def test_volume_hill_no_decays_naturally_instead_of_pinning():
    v_peak = VolumeTransmission(n=32, no_tau=1000.0, ltp_field_mode="peak_normalized")
    v_hill = VolumeTransmission(n=32, no_tau=1000.0, ltp_field_mode="hill", no_hill_k=0.05, no_hill_n=1.0)
    ca_pulse = torch.zeros(32)
    ca_pulse[16] = 10.0
    spikes_pulse = torch.zeros(32)
    spikes_pulse[16] = 1.0
    v_peak.step(ca_pulse, spikes_pulse, dt_ms=1.0)
    v_hill.step(ca_pulse, spikes_pulse, dt_ms=1.0)
    # Remove source and advance 10 * tau_no ms.
    zero = torch.zeros(32)
    v_peak.step(zero, zero, dt_ms=10000.0)
    v_hill.step(zero, zero, dt_ms=10000.0)
    assert float(v_peak.ltp_field().max()) == pytest.approx(1.0)
    assert float(v_hill.ltp_field().max()) < 0.01
    assert torch.equal(v_hill.no, v_peak.no)  # Underlying physical NO field is identical.

    # Hill exponent n != 1 stays finite and decays to 0 at zero NO.
    v_hill2 = VolumeTransmission(n=32, no_tau=1000.0, ltp_field_mode="hill", no_hill_k=0.05, no_hill_n=2.0)
    v_hill2.step(ca_pulse, spikes_pulse, dt_ms=1.0)
    val_hot = float(v_hill2.ltp_field().max())
    v_hill2.step(zero, zero, dt_ms=10000.0)
    assert 0.0 < float(v_hill2.ltp_field().max()) < val_hot < 1.0

    with pytest.raises(ValueError):
        VolumeTransmission(n=8, ltp_field_mode="unknown")
    with pytest.raises(ValueError):
        VolumeTransmission(n=8, ltp_field_mode="hill", no_hill_k=0.0)


def test_sparse_mesh_projection_flag_parity():
    moe_dense = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=64, n_in=16, seed=31, sparse_mesh_projection=False)
    moe_sparse = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=64, n_in=16, seed=31, sparse_mesh_projection=True)
    x = torch.randn(1, 16)
    out_d = moe_dense.step(x, learn=False)
    out_s = moe_sparse.step(x, learn=False)
    assert torch.allclose(out_d.mesh_activity, out_s.mesh_activity, rtol=1e-5, atol=1e-6)


def test_physics_core_sha256_partitions_cleanly():
    manifest = source_partition_manifest()
    assert manifest["core_file_count"] > 0
    assert manifest["harness_file_count"] > 0
    assert manifest["full_runtime_sha256"] == runtime_source_sha256()
    assert physics_core_sha256() == manifest["core_sha256"]
    assert not (set(manifest["core_files"]) & set(manifest["harness_files"]))
    assert any(p.startswith("v1_spec/") for p in manifest["harness_files"])
    assert "organism/flat.py" in manifest["core_files"]
    assert "cortex/spiking_language.py" in manifest["core_files"]
