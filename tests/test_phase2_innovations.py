"""Tests for Phase 2 opt-in innovations (executed via GitHub Actions CI)."""
from __future__ import annotations

import math
import pytest
import torch

from ziwago.cognition.language.stop_gate import StopDecisionGate
from ziwago.cortex.delay_ring import BitPackedDelayRing, deterministic_edge_delay
from ziwago.cortex.moe_cortex import (
    CorticalSynapticMesh,
    MeshChemicalSnapshot,
    SparselyGatedCorticalMoE,
)
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.organism.physiology import OrganismPhysiology, PhysiologyConfig


def _chem(tick_id: int, n_zones: int, ach: float = 0.5) -> MeshChemicalSnapshot:
    return MeshChemicalSnapshot(
        tick_id=tick_id,
        phase="awake",
        global_state={"ne": 0.3, "ach": ach, "p_release": 1.0, "da": 0.5, "da_phasic": 0.5, "f_mod": 1.0},
        zone_state=torch.tensor([[1.0, 0.0, 0.1]] * n_zones, dtype=torch.float32),
        reference_state={"ne": 0.3, "alpha2a_tonus": 0.0},
    )


def test_mesh_phase2_defaults_keep_snapshot_clean():
    mesh = CorticalSynapticMesh(n_zones=2, n_population=16, seed=1)
    for key in ("competition_mode", "coincidence_gain", "integration_mode", "timescale_banks"):
        assert key not in mesh.__dict__


def test_mesh_coincidence_top2_fires_bonus_only_on_two_zones():
    mesh_wta = CorticalSynapticMesh(n_zones=2, n_population=16, seed=3, competition_mode="wta")
    mesh_coin = CorticalSynapticMesh(
        n_zones=2, n_population=16, seed=3, competition_mode="coincidence_top2", coincidence_gain=0.5
    )
    weights = torch.tensor([0.5, 0.5])
    # Single active zone: coincidence bonus must be strictly zero.
    s_single = torch.zeros(2, 1, 16)
    s_single[0, 0, :4] = 1.0
    p_wta = mesh_wta.integrate(s_single, weights, _chem(1, 2), tick_id=1)
    p_coin = mesh_coin.integrate(s_single, weights, _chem(1, 2), tick_id=1)
    assert torch.allclose(p_wta.activity, p_coin.activity)

    # Both zones drive identical targets: coincidence output must strictly exceed WTA.
    mesh_coin.zone_targets[1].copy_(mesh_coin.zone_targets[0])
    mesh_wta.zone_targets[1].copy_(mesh_wta.zone_targets[0])
    s_both = torch.zeros(2, 1, 16)
    s_both[0, 0, :4] = 1.0
    s_both[1, 0, :4] = 1.0
    p_wta2 = mesh_wta.integrate(s_both, weights, _chem(2, 2), tick_id=2)
    p_coin2 = mesh_coin.integrate(s_both, weights, _chem(2, 2), tick_id=2)
    assert float(p_coin2.activity.sum()) > float(p_wta2.activity.sum())


def test_mesh_gated_blend_and_timescale_banks_preserve_context():
    mesh = CorticalSynapticMesh(
        n_zones=2, n_population=32, seed=5,
        integration_mode="gated_blend",
        timescale_banks=(0.30, 0.60, 0.85, 0.96),
    )
    weights = torch.tensor([0.5, 0.5])
    s_hot = torch.zeros(2, 1, 32)
    s_hot[0, 0, :] = 1.0
    mesh.integrate(s_hot, weights, _chem(1, 2, ach=0.5), tick_id=1)
    # Weak fresh input on tick 2 still yields an honest zonal winner AND retains memory.
    s_weak = torch.zeros(2, 1, 32)
    s_weak[1, 0, :] = 0.05
    p2 = mesh.integrate(s_weak, weights, _chem(2, 2, ach=0.5), tick_id=2)
    assert bool((p2.final_source >= 0).any())
    # Slow bank (idx % 4 == 3) decays strictly slower than fast bank (idx % 4 == 0).
    s_zero = torch.zeros(2, 1, 32)
    p3 = mesh.integrate(s_zero, weights, _chem(3, 2, ach=0.5), tick_id=3)
    fast_mean = float(p3.activity[0, 0::4].mean())
    slow_mean = float(p3.activity[0, 3::4].mean())
    assert slow_mean > fast_mean > 0.0


def test_bitpacked_delay_ring_and_moe_heterogeneous_delays():
    ring = BitPackedDelayRing(n_zones=16, n_population=1024, max_delay=63)
    assert ring.storage_bytes == 64 * 16 * 128  # exact 128 KiB
    spikes = torch.zeros(1, 1024)
    spikes[0, [0, 7, 8, 511, 1023]] = 1.0
    ring.push_tick(0, {3: spikes})
    # Unobserved pre-history returns (None, False).
    assert ring.read_delayed(0, 3, 1) == (None, False)
    got, ok = ring.read_delayed(5, 3, 5)
    assert ok is True and got is not None
    assert torch.equal(got, spikes)

    # Roundtrip snapshot export/load.
    snap = ring.export_state()
    ring2 = BitPackedDelayRing(n_zones=16, n_population=1024, max_delay=63)
    ring2.load_state(snap)
    got2, ok2 = ring2.read_delayed(5, 3, 5)
    assert ok2 is True and torch.equal(got2, spikes)
    assert 1 <= deterministic_edge_delay(1, 3, 8) <= 8

    # Default MoE stays clean; opt-in heterogeneous mode pushes ticks cleanly.
    moe_def = SparselyGatedCorticalMoE(n_columns=3, neurons_per_column=32, n_in=16, seed=9)
    assert "inter_column_delay_mode" not in moe_def.__dict__
    moe_del = SparselyGatedCorticalMoE(
        n_columns=3, neurons_per_column=32, n_in=16, seed=9,
        inter_column_delay_mode="heterogeneous", max_inter_column_delay=4,
    )
    x = torch.randn(1, 16)
    for _ in range(5):
        out = moe_del.step(x, learn=False)
        assert torch.isfinite(out.mesh_activity).all()


def test_stop_decision_gate_separates_continue_and_stop():
    gate = StopDecisionGate(d_features=516, learning_rate=0.2, temperature=4.0, seed=11)
    g = torch.Generator().manual_seed(17)
    x_cont = torch.randn(516, generator=g)
    x_cont /= x_cont.norm()
    x_stop = torch.randn(516, generator=g)
    x_stop /= x_stop.norm()
    for _ in range(12):
        gate.learn(x_cont, is_stop=False)
        gate.learn(x_stop, is_stop=True)
    assert gate.should_stop(x_stop) is True
    assert gate.should_stop(x_cont) is False
    snap = gate.export_state()
    gate2 = StopDecisionGate(d_features=516)
    gate2.load_state(snap)
    assert gate2.stop_probability(x_stop) == pytest.approx(gate.stop_probability(x_stop))


def test_physiology_smooth_pressure_and_bistable_opt_in():
    default_cfg = PhysiologyConfig()
    assert default_cfg.plasticity_deadzone_mode == "hard_threshold"
    assert default_cfg.plasticity_pressure_taper == 0.10
    assert default_cfg.bistable_feedback_gain == 0.0

    p_hard = OrganismPhysiology(n_zones=2, cfg=PhysiologyConfig())
    p_smooth = OrganismPhysiology(
        n_zones=2,
        cfg=PhysiologyConfig(plasticity_deadzone_mode="smooth_pressure", plasticity_pressure_taper=0.10),
    )
    for p in (p_hard, p_smooth):
        p.process_s = 0.63  # Inside the awake dead zone (sleep_threshold == 0.60).
    assert p_hard.f_mod() == 0.0
    assert p_smooth.f_mod() > 0.0
    # Strict zero remains mandatory during sleep and energy deficit.
    p_smooth.phase = "nrem"
    p_smooth.is_awake = False
    assert p_smooth.f_mod() == 0.0

    # Bistable gain alters equilibrium curve smoothly and remains valid at runtime.
    p_bi = OrganismPhysiology(n_zones=2, cfg=PhysiologyConfig(bistable_feedback_gain=2.5))
    p_bi.physiology_cfg._validate_runtime()
    v_lo, _ = p_bi._switch_targets(0.6, 0.1, 0.3, 0.0)
    v_hi, _ = p_bi._switch_targets(0.6, 0.9, 0.3, 0.0)
    assert v_hi > v_lo
    assert math.isfinite(v_lo) and math.isfinite(v_hi)


def test_learn_token_wrapper_signature_preserved():
    moe = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=32, n_in=16, seed=2)
    loop = SpikingLanguageLoop(moe, seed=4, logit_scale=4.0, adaptive_logit_scale_enabled=True)
    loop.ensure_tokens([1, 2])
    captured = {}
    orig = loop._learn_token

    def wrapper(out, target, ids, mod, modulators, *, coincidence=None, predicted=None):
        captured["keys"] = (coincidence is not None, predicted is not None)
        return orig(out, target, ids, mod, modulators, coincidence=coincidence, predicted=predicted)

    loop._learn_token = wrapper  # type: ignore[method-assign]
    out = moe.step(torch.randn(1, 16), learn=False)
    loop.predict(out, loop.token_ids)
    receipt = loop.learn(out, 1, loop.token_ids)
    assert receipt["updated"] is True or receipt.get("skip_reason") == "no_mesh_winner_event"
