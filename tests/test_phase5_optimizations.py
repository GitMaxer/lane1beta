"""Tests for Phase 5 optimizations, protected fan-in, receptor adaptation, and T4 harness fixes.

Executed via GitHub Actions CI (no heavy local runs required).
"""
from __future__ import annotations

import inspect
import math
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.probes.t4_phase12_ablation import (
    bench_mesh_arm,
    bench_mesh_learn_vectorize,
    bench_sll_logit_scale,
)
from ziwago.core.multirate import MinicolumnStateHierarchy
from ziwago.core.receptor_adaptation import (
    conservative_graph_step,
    exact_held_input_step,
    multiscale_trace_step,
)
from ziwago.core.synapse import GenesisSynapse, USSynapseCfg
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE, _project_zonal_events
from ziwago.cortex.next16_core import (
    DynamicNeuromodulatoryBCMGate,
    FusiZenkeCascadeMetaplasticityShield,
    TwoCompartmentLarkumMicrocircuit,
)


def test_project_spikes_packed_validation_parity_cpu():
    g = torch.Generator().manual_seed(7)
    z, b, p, k = 4, 8, 512, 4
    # Very sparse (< 2% nonzero) so sparse path engages on CPU.
    spikes = (torch.rand((z, b, p), generator=g) > 0.992).float()
    targets = torch.randint(0, p, (z, p, k), generator=g)
    weights = torch.rand((z, p, k), generator=g)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    dense = _project_zonal_events(spikes, targets, weights, k, allow_sparse=False)
    sparse = _project_zonal_events(spikes, targets, weights, k, allow_sparse=True)
    assert torch.allclose(dense, sparse, atol=1e-6)


def test_moe_packed_release_fast_alif_and_routing_telemetry():
    moe = SparselyGatedCorticalMoE(n_columns=4, neurons_per_column=32, n_in=16, seed=11)
    moe.columns[0].pyr.theta.add_(1.5)
    rel = moe.release_fast_alif_offset() if hasattr(moe, "release_fast_alif_offset") else None
    if rel is not None:
        assert rel["applied"] is True
        assert rel["neurons_with_fast_offset"] > 0
        assert math.isfinite(rel["mean_abs_fast_offset_before_mV"])
        assert math.isfinite(rel["max_abs_fast_offset_before_mV"])
    tel = moe.routing_telemetry()
    assert tel["total_columns"] == 4
    assert isinstance(tel["zone_identity"], list) and len(tel["zone_identity"]) == 4


def test_synapse_structural_plasticity_min_fan_in_protects_rows():
    syn = GenesisSynapse(n_pre=16, n_post=8, cfg=USSynapseCfg(density=0.5), seed=19)
    with torch.no_grad():
        syn.mask.zero_()
        syn.mask[:, :4] = True
        syn.w_slow.zero_()
        syn.w_fast.zero_()
        syn.tag.zero_()
        syn.spine_age.fill_(100.0)
        syn.spine_health.fill_(0.05)
    with pytest.raises(ValueError, match="min_fan_in"):
        syn.structural_plasticity(min_fan_in=-1)
    pruned, _ = syn.structural_plasticity(
        prune_thresh=0.5, max_frac=1.0, allow_pruning=True, allow_sprouting=False, min_fan_in=2
    )
    assert pruned == 16  # 4 -> 2 edges per row across 8 rows.
    assert bool((syn.mask.sum(dim=1) == 2).all())

    # Default min_fan_in=0 still allows pruning down to 0.
    pruned_all, _ = syn.structural_plasticity(
        prune_thresh=0.5, max_frac=1.0, allow_pruning=True, allow_sprouting=False, min_fan_in=0
    )
    assert pruned_all == 16
    assert int(syn.mask.sum().item()) == 0


def test_receptor_adaptation_exact_held_input_and_mass_conservation():
    s0 = torch.tensor([0.0, 0.5, 1.0])
    d = torch.tensor([0.0, 2.0, 5.0])
    # Huge dt_ms=10_000 must stay bounded in [0, 1] and converge to exact s_inf.
    s_big = exact_held_input_step(s0, d, tau_on_ms=20.0, tau_off_ms=100.0, dt_ms=10_000.0)
    k_on = d / 20.0
    s_inf = k_on / (k_on + 1.0 / 100.0)
    assert torch.allclose(s_big, s_inf, atol=1e-6)
    assert bool(((s_big >= 0.0) & (s_big <= 1.0)).all())
    # Exact semigroup property: two steps of dt=10 equal one step of dt=20.
    s_20 = exact_held_input_step(s0, d, tau_on_ms=20.0, tau_off_ms=100.0, dt_ms=20.0)
    s_10 = exact_held_input_step(s0, d, tau_on_ms=20.0, tau_off_ms=100.0, dt_ms=10.0)
    s_10_10 = exact_held_input_step(s_10, d, tau_on_ms=20.0, tau_off_ms=100.0, dt_ms=10.0)
    assert torch.allclose(s_20, s_10_10, atol=1e-6)

    traces = torch.zeros(3, 4)
    imp = torch.ones(4)
    out = multiscale_trace_step(traces, imp, (10.0, 50.0, 200.0), dt_ms=5.0)
    out2 = multiscale_trace_step(out, torch.zeros(4), (10.0, 50.0, 200.0), dt_ms=5.0)
    assert out2[0, 0] < out2[1, 0] < out2[2, 0]

    mass = torch.tensor([10.0, 0.0, 2.0, 0.5], dtype=torch.float64)
    cond = torch.tensor([
        [0.0, 0.8, 0.1, 0.0],
        [0.8, 0.0, 0.3, 0.2],
        [0.1, 0.3, 0.0, 0.5],
        [0.0, 0.2, 0.5, 0.0],
    ], dtype=torch.float64)
    after, stats = conservative_graph_step(mass, cond, dt_ms=5.0)
    assert stats["mass_drift"] < 1e-12
    assert bool((after >= 0.0).all())
    assert stats["substeps"] >= 1.0


def test_next16_core_packed_syncs():
    bcm = DynamicNeuromodulatoryBCMGate(d_sdr=32)
    x = torch.zeros(32)
    x[:4] = 1.0
    r1 = bcm.evaluate_neuromodulatory_gate(x)
    r2 = bcm.evaluate_neuromodulatory_gate(x)
    assert math.isfinite(r1["bcm_gain"]) and math.isfinite(r1["ne_surprise"])
    assert 0.0 <= r1["redundancy"] <= 1.0
    assert r2["redundancy"] > 0.0

    mc = TwoCompartmentLarkumMicrocircuit(d_vec=16)
    g = torch.Generator().manual_seed(5)
    res = mc.step_microcircuit(torch.randn(16, generator=g), torch.randn(16, generator=g))
    assert math.isfinite(res["apical_prediction_error_norm"])
    assert math.isfinite(res["urbanczik_senn_error_norm"])

    shield = FusiZenkeCascadeMetaplasticityShield()
    shield._ensure(torch.ones(8, 4), None)
    shield.u_slow.fill_(0.5)
    st = shield.stats()
    assert st["rows"] == 8
    assert st["trace_mean"] == pytest.approx(0.5, abs=1e-5)
    assert math.isfinite(st["attenuation_median"])


def test_multirate_packed_sleep_conductances_on_wakeup():
    eng = MinicolumnStateHierarchy(n_neurons=32, tile_size=16, cold_silence_ticks=2)
    aff = torch.zeros(32)
    spk = torch.zeros(32)
    v = torch.full((32,), -65.0)
    ad = torch.zeros(32)
    ga = torch.full((32,), 0.4)
    gn = torch.full((32,), 0.2)
    gg = torch.full((32,), 0.7)
    for tick in range(1, 5):
        eng.update_tiers(tick, aff, spk, v, ad, g_ampa=ga, g_nmda=gn, g_gaba=gg)
    aff[0] = 5.0
    eng.update_tiers(5, aff, spk, v, ad, g_ampa=ga, g_nmda=gn, g_gaba=gg)
    wu = eng.last_wakeup
    assert wu
    assert wu["g_ampa_sleep_used"] == pytest.approx(0.4, abs=1e-5)
    assert wu["g_nmda_sleep_used"] == pytest.approx(0.2, abs=1e-5)
    assert wu["g_gaba_sleep_used"] == pytest.approx(0.7, abs=1e-5)


def test_t4_ablation_harness_cpu_smoke():
    dev = torch.device("cpu")
    arm = bench_mesh_arm(zones=4, neurons=64, device=dev, ticks=4, seed=7)
    assert 0.0 <= arm["eventful_fraction"] <= 1.0
    vec = bench_mesh_learn_vectorize(zones=4, neurons=64, device=dev, ticks=4, seed=7)
    assert vec["vectorize_False"]["update_norm"] == pytest.approx(vec["vectorize_True"]["update_norm"], abs=1e-6)
    sll = bench_sll_logit_scale(dev, 7)
    assert sll["beta_16"]["target_prob"] > sll["beta_1"]["target_prob"]


def test_flat_present_language_window_accepts_fixed_recovery_windows():
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14

    sig = inspect.signature(ZiwagoPureSynapticDialogueOrganismV14._present_language_window)
    assert "fixed_recovery_windows" in sig.parameters
    assert sig.parameters["fixed_recovery_windows"].default is False
