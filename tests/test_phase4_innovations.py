"""Tests for Phase 4 opt-in innovations, D2H packing, and Wave46/48 helpers.

Executed via GitHub Actions CI (no heavy local runs required).
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.probes.audit_monolith_and_syncs import scan_repo
from tools.probes.eos_diagnostics import diagnose_eos
from ziwago.cognition.language.factorized_readout import FactorizedSpikeReadout
from ziwago.cognition.language.stop_gate import StopDecisionGate
from ziwago.config import HippocampusCfg
from ziwago.core.criticality import CriticalityMonitor
from ziwago.core.synapse import GenesisSynapse, USSynapseCfg
from ziwago.cortex.compiled_kernels import compile_dense_drive_fn, compile_mesh_integrate_fn
from ziwago.cortex.moe_cortex import (
    AstroNMDALinearRecurrence,
    CorticalSynapticMesh,
    MeshChemicalSnapshot,
    SparselyGatedCorticalMoE,
    ZoneEventFrame,
)
from ziwago.cortex.native_sltt_bridge import fit_sltt_from_native_frames, frames_to_sltt_tensors
from ziwago.cortex.sltt_mesh_trainer import SLTTFullMeshTrainer
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.integrated import IntegrationConfig
from ziwago.scco.replay_allocation import allocation_coverage, plan_allocation
from ziwago.scco.replay_homeostasis import plan_scan


def _receipt(event: str, priority: float, *, epoch: int | None = None, offset: int = 0, pos: int = 0, token: int = 10):
    row = {
        "priority": priority,
        "columns": [],
        "learning_receipt": {
            "loss_status": "scored",
            "event_id": event,
            "pair_id": "p0",
            "loss": 1.0,
            "target_position": pos,
            "window_offset": offset,
            "event_position": offset + pos,
            "target_token_id": token,
            "prefix_ids": [1] * pos,
        },
    }
    if epoch is not None:
        row["allocation_awake_epoch"] = epoch
    return row


def test_neuron_packed_refractory_dwell_summary():
    moe = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=32, n_in=16, seed=7)
    col = moe.columns[0]
    x_ff = torch.full((1, 16), 2.0)
    x_fb = torch.zeros(1, 32)
    out = col.step(x_ff=x_ff, x_fb=x_fb, f_mod=1.0, vip_mod=0.35, learn=False, capture_refractory_dwell=True)
    summary = out.refractory_dwell_summary
    assert isinstance(summary, dict)
    assert summary["valid"] is True
    assert summary["batch_size"] == 1
    assert summary["qualifying_count"] <= summary["refractory_expiring_supra_count"] <= summary["refractory_blocked_supra_count"]
    for key in (
        "ca_before_mean", "ca_after_mean", "ca_delta_mean",
        "ca_after_min", "ca_after_max", "atp_before_mean",
        "atp_after_mean", "atp_delta_mean", "ahp_conductance_used_mean",
    ):
        assert key in summary and math.isfinite(float(summary[key]))


def test_synapse_packed_homeostatic_scale_and_scaffold_stats():
    syn = GenesisSynapse(n_pre=16, n_post=16, cfg=USSynapseCfg(), seed=5)
    report = syn.homeostatic_scale(rate=0.1)
    assert isinstance(report, dict)
    assert report["rows_total"] == 16
    assert report["nonfinite_weight_count"] == 0
    assert report["weight_explosion"] is False
    assert report["status"] in ("applied", "missing_or_invalid_target_norm", "no_valid_rows")
    scaf = syn.scaffold_stats()
    assert math.isclose(scaf["plastic_frac"] + scaf["soft_frac"] + scaf["hard_frac"], 1.0, abs_tol=1e-5)
    assert scaf["estimated_half_life_ticks"] > 0.0
    assert math.isfinite(scaf["mean_si_importance"])


def test_astro_nmda_packed_syncs_step_and_chunk():
    rec = AstroNMDALinearRecurrence(d_model=16, seed=11)
    g = torch.Generator().manual_seed(17)
    x1 = torch.randn(16, generator=g)
    x2 = torch.randn(16, generator=g)
    out1 = rec.step(x1, surprise_f=0.2, learn=True)
    out2 = rec.step(x2, surprise_f=0.6, learn=False)
    assert out1["apical_context_vec"].shape == (16,)
    assert out2["apical_context_vec"].shape == (16,)
    assert math.isfinite(rec.last_denominator_mean)
    assert math.isfinite(rec.last_sharpness_ratio)
    seq = torch.randn(5, 16, generator=g)
    surp = torch.tensor([0.1, 0.4, 0.8, 0.2, 0.5])
    chunk = rec.step_chunk_vectorized(seq, surp)
    assert chunk.shape == (5, 16)
    assert bool(torch.isfinite(chunk).all())
    assert math.isfinite(rec.last_denominator_mean)
    assert math.isfinite(rec.last_sharpness_ratio)


def test_mesh_vectorize_learn_ticks_parity():
    mesh_loop = CorticalSynapticMesh(n_zones=4, n_population=32, connections_per_source=4, seed=19)
    mesh_vec = CorticalSynapticMesh(n_zones=4, n_population=32, connections_per_source=4, seed=19)
    mesh_vec.vectorize_learn_ticks = True
    g = torch.Generator().manual_seed(29)
    credit = torch.randn(5, 32, generator=g) * 0.2
    z_traces = [torch.rand(mesh_loop.zone_connection_weights.shape, generator=g) for _ in range(5)]
    r_traces = [torch.rand(mesh_loop.recurrent_connection_weights.shape, generator=g) for _ in range(5)]
    rg_ticks = [0.6, 1.0, 1.4, 0.8, 1.2]
    n1 = mesh_loop.learn(
        credit, dopamine=0.7,
        eligibility_by_tick=z_traces,
        recurrent_eligibility_by_tick=r_traces,
        recurrent_plasticity_gain_by_tick=rg_ticks,
    )
    n2 = mesh_vec.learn(
        credit, dopamine=0.7,
        eligibility_by_tick=z_traces,
        recurrent_eligibility_by_tick=r_traces,
        recurrent_plasticity_gain_by_tick=rg_ticks,
    )
    assert math.isfinite(n1) and math.isfinite(n2)
    assert torch.allclose(mesh_loop.zone_connection_weights, mesh_vec.zone_connection_weights, atol=1e-6)
    assert torch.allclose(mesh_loop.recurrent_connection_weights, mesh_vec.recurrent_connection_weights, atol=1e-6)


def test_moe_per_zone_x_ff_channel_isolation():
    moe = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=32, n_in=16, seed=23)
    x_dummy = torch.zeros(1, 16)
    per_zone = torch.zeros(2, 16)
    per_zone[0] = 3.0
    per_zone[1] = -2.0
    out = moe.step(x_dummy, route_lock_ids=[0, 1], per_zone_x_ff=per_zone, learn=False)
    assert out.active_expert_ids == [0, 1]
    assert torch.allclose(moe.columns[0]._last_x_ff, per_zone[0:1])
    assert torch.allclose(moe.columns[1]._last_x_ff, per_zone[1:2])
    with pytest.raises(ValueError, match="per_zone_x_ff"):
        moe.step(x_dummy, route_lock_ids=[0, 1], per_zone_x_ff=torch.zeros(3, 16), learn=False)
    bad = per_zone.clone()
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError, match="per_zone_x_ff"):
        moe.step(x_dummy, route_lock_ids=[0, 1], per_zone_x_ff=bad, learn=False)


def test_criticality_ensemble_mr_and_stability_margin():
    mon = CriticalityMonitor()
    rng = np.random.default_rng(123)
    t_len = 80
    true_m = 0.70
    drive = 0.8 * np.sin(np.linspace(0.0, 12.0 * math.pi, t_len))
    trials = []
    for _ in range(60):
        x = np.zeros(t_len, dtype=np.float64)
        for t in range(1, t_len):
            x[t] = true_m * (x[t - 1] - drive[t - 1]) + drive[t] + rng.normal(0.0, 0.25)
        trials.append(x.tolist())
    est = mon.ensemble_mr_estimate(trials, max_lag=8)
    assert est["ready"] is True
    assert 0.55 <= float(est["m_hat"]) <= 0.85
    assert float(est["r2"]) > 0.7

    # Pseudo-replication guard: identical traces must be rejected.
    dup = mon.ensemble_mr_estimate([trials[0], list(trials[0]), list(trials[0])], max_lag=8)
    assert dup["ready"] is False
    assert dup["reason"] == "identical_traces_pseudoreplication"

    stable = mon.delayed_loop_stability_margin(retain=0.8, rate=0.2, gain_eq=1.0, sensitivity_beta=1.0)
    assert stable["uniformly_stable"] is True
    assert float(stable["sufficient_bound"]) < 1.0
    unstable = mon.delayed_loop_stability_margin(retain=0.8, rate=2.0, gain_eq=1.5, sensitivity_beta=1.0)
    assert unstable["uniformly_stable"] is False
    assert float(unstable["sufficient_bound"]) > 1.0


def test_hippocampus_provenance_and_default_transition_policy():
    cfg = HippocampusCfg(n_ec=16, n_dg=48, n_ca3=64)
    hip = Hippocampus(cfg, seed=7)
    g = torch.Generator().manual_seed(41)
    for _ in range(4):
        hip.step(torch.randn(16, generator=g), ach=0.8, adenosine=0.1, learn=True)
    rep_legacy: dict[str, object] = {}
    hip.swr_replay(learn=False, transition_report=rep_legacy)
    assert set(rep_legacy.keys()) == {"policy", "eligible", "accepted", "skipped"}
    assert rep_legacy["policy"] == "legacy"
    assert hip.swr_transition_provenance("legacy") == "legacy_adjacency"

    hip.default_transition_policy = "provenance_only"
    rep_prov: dict[str, object] = {}
    hip.swr_replay(learn=False, transition_report=rep_prov)
    assert set(rep_prov.keys()) == {"policy", "eligible", "accepted", "skipped"}
    assert rep_prov["policy"] == "provenance_only"
    assert hip.swr_transition_provenance() == "observed_swr_chronology"

    rem_out = hip._rem_recombine_validated()
    assert rem_out["transition_provenance"] == "inferred_rem_bridge"


def test_sleep_replay_atp_floor_throttles_nrem_replay():
    if str(ROOT / "tests") not in sys.path:
        sys.path.insert(0, str(ROOT / "tests"))
    from test_scco_integration import reduced

    cfg = IntegrationConfig()
    assert not hasattr(cfg, "sleep_replay_atp_floor")
    c = reduced(4041)
    l = c.life
    cue = torch.ones(64)
    out = l.tick(c, cue)
    l.record_credit(c, cue, out, 1.0)
    c.chemistry.request_sleep()
    c.chemistry.zone_atp.fill_(0.50)
    l.last_replay_ms = -1000.0
    l.cfg.sleep_replay_atp_floor = 1.5
    with pytest.raises(ValueError, match="sleep_replay_atp_floor"):
        l.atomic_tick(c, torch.zeros(64))
    l.cfg.sleep_replay_atp_floor = 0.95
    l.atomic_tick(c, torch.zeros(64))
    assert l.replay_events == 0
    assert len(l.replay) == 1
    # Restoring default (0.0) allows replay again when ATP is untouched.
    delattr(l.cfg, "sleep_replay_atp_floor")
    l.last_replay_ms = -1000.0
    l.atomic_tick(c, torch.zeros(64))
    assert l.replay_events >= 1


def test_sll_attach_stop_gate_and_factorized_readout_diagnostics():
    moe = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=64, n_in=16, seed=3)
    loop = SpikingLanguageLoop(moe, seed=5)
    loop.ensure_tokens([10, 20, 30])
    gate = StopDecisionGate(d_features=loop.d_features, seed=7)
    fact = FactorizedSpikeReadout(d_features=loop.d_features, n_vocab=64, n_clusters=8, seed=9)
    loop.attach_stop_gate(gate)
    loop.attach_factorized_readout(fact)
    feat = torch.randn(loop.d_features, generator=torch.Generator().manual_seed(13))
    diag = loop.optional_head_diagnostics(feat)
    assert 0.0 <= float(diag["stop_prob"]) <= 1.0
    assert 0 <= int(diag["factorized_top1_token"]) < 64
    assert math.isfinite(float(diag["factorized_top1_logp"]))


def test_native_sltt_bridge_validates_and_emits_not_accepted():
    mesh = CorticalSynapticMesh(n_zones=4, n_population=64, connections_per_source=4, seed=13)
    moe = SparselyGatedCorticalMoE(n_columns=4, neurons_per_column=64, n_in=16, seed=13)
    loop = SpikingLanguageLoop(moe, seed=15)
    loop.ensure_tokens([10, 20, 30, 40])
    trainer = SLTTFullMeshTrainer(mesh, loop, competition_mode="coincidence_top2", integration_mode="gated_blend")
    g = torch.Generator().manual_seed(37)
    frames = []
    for t in range(4):
        chem = MeshChemicalSnapshot(
            tick_id=10 + t, phase="awake",
            global_state={"ne": 0.3, "ach": 0.6, "p_release": 1.0, "da": 0.5, "da_phasic": 0.5, "f_mod": 1.0},
            zone_state=torch.tensor([[1.0, 0.0, 0.1]] * 4, dtype=torch.float32),
            reference_state={"ne": 0.3, "alpha2a_tonus": 0.0},
        )
        frames.append(ZoneEventFrame(
            tick_id=10 + t,
            active_zone_ids=(0, 1, 2, 3),
            zone_weights=torch.full((4,), 0.25),
            spikes_by_zone=(torch.rand((4, 2, 64), generator=g) > 0.85).float(),
            chemistry=chem,
            prediction_error_by_zone=torch.full((4,), 0.2),
        ))
    # Reject non-increasing ticks.
    with pytest.raises(ValueError, match="strictly increasing"):
        frames_to_sltt_tensors([frames[1], frames[0]])
    targets = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 1]], dtype=torch.long)
    bundle = fit_sltt_from_native_frames(trainer, frames, targets, lr=0.05)
    assert bundle["status"] == "NOT_ACCEPTED"
    assert bundle["provenance"] == "exact_native_zone_event_frames"
    assert bundle["tick_ids"] == (10, 11, 12, 13)
    assert bundle["ach_seq"] == pytest.approx((0.6, 0.6, 0.6, 0.6))
    zw = bundle["candidates"]["mesh"]["zone_connection_weights"]
    assert torch.allclose(zw.sum(dim=-1), torch.ones_like(zw.sum(dim=-1)), atol=1e-5)


def test_compiled_kernels_eager_fallback_transparent():
    drive = compile_dense_drive_fn(enabled=False)
    assert drive.backend == "eager"
    assert drive.fallback_reason == "disabled_opt_in"
    g = torch.Generator().manual_seed(5)
    spikes = torch.rand(2, 4, generator=g)
    w_s = torch.randn(3, 4, generator=g)
    w_f = torch.randn(3, 4, generator=g)
    u = torch.ones(2, 4)
    m = torch.ones(3, 4)
    ref = ((spikes * u) @ ((w_s + 0.5 * w_f) * m).t())
    assert torch.allclose(drive(spikes, w_s, w_f, u, m, 0.5), ref)

    integ = compile_mesh_integrate_fn(enabled=True, device="cpu")
    assert integ.backend == "eager"
    assert integ.fallback_reason == "cuda_unavailable:cpu"
    w = torch.tensor([[0.0, 1.0]])
    r = torch.tensor([[0.4, 0.2]])
    out = integ(w, r, 0.5)
    assert torch.allclose(out, torch.tensor([[0.4, 0.6]]))


def test_wave46_48_helpers_and_eos_diagnostics():
    q = [_receipt("old1", 0.9, epoch=0), _receipt("old2", 0.8, epoch=0)]
    inc = _receipt("new1", 0.7, epoch=10)
    kept, report = plan_allocation(q, inc, capacity=2, epoch=10)
    assert len(kept) == 2
    assert report["allocation"]["reservation_applied"] is True
    assert allocation_coverage([q[0], inc], epoch=10) == {"awake_epoch": 10, "fresh_events": 1, "carried_events": 1}

    scan_hold = plan_scan(q, capacity=4, zone_atp=[0.2], zone_ado=[0.5], energy_floor=0.5, base_interval_ms=10, elapsed_ms=100)
    assert scan_hold.permitted is False and scan_hold.reason == "energy_hold"
    scan_go = plan_scan(q, capacity=2, zone_atp=[0.95], zone_ado=[0.0], energy_floor=0.1, base_interval_ms=10, elapsed_ms=100)
    assert scan_go.permitted is True and scan_go.reason == "scan"

    eos_out = diagnose_eos(
        {
            "selected_surface_token_ids": [1, 2],
            "selected_decoder_decision_token_ids": [1, 2, 99],
            "generation_finish_reason": "learned_eos",
            "main_beam_entered": True,
            "generation_route": "beam_decoder",
            "eos_selected": True,
        },
        accepted_ids={(1, 2)},
        eos=99,
        ticks=3,
    )
    assert eos_out["classification"] == "valid_eos_correct"
    assert eos_out["committed_native_eos"] is True


def test_audit_monolith_and_syncs_static_probe():
    report = scan_repo(ROOT / "ziwago", top_n=10)
    assert report["parse_errors"] == []
    assert report["total_d2h_sync_calls"] > 0
    top_paths = [row["path"] for row in report["top_by_lines"]]
    assert "organism/flat.py" in top_paths
