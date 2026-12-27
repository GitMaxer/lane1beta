"""Tests for Phase 7 fixes directly driven by Dot's T4 & causal localization receipts (#22)."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.probes.t4_phase12_ablation import bench_feedforward_pv_damping, bench_sltt_accumulation
from ziwago.cortex.moe_cortex import CorticalSynapticMesh, MeshChemicalSnapshot, SparselyGatedCorticalMoE, ZoneEventFrame
from ziwago.cortex.native_sltt_bridge import fit_sltt_from_native_frames
from ziwago.cortex.sltt_mesh_trainer import SLTTFullMeshTrainer
from ziwago.cortex.spiking_language import SpikingLanguageLoop


def test_sltt_sequence_accumulation_reduces_fixed_replay_loss_on_alternating_targets():
    mesh = CorticalSynapticMesh(n_zones=4, n_population=64, connections_per_source=4, seed=13)
    moe = SparselyGatedCorticalMoE(n_columns=4, neurons_per_column=64, n_in=16, seed=13)
    loop = SpikingLanguageLoop(moe, seed=15)
    loop.ensure_tokens([10, 20, 30])
    trainer = SLTTFullMeshTrainer(mesh, loop)

    t_len = 16
    g = torch.Generator().manual_seed(31)
    # Give target 0 and target 1 distinct sparse spike patterns (mirroring alternating windows).
    spikes_seq = torch.zeros((t_len, 4, 1, 64))
    for t in range(t_len):
        if (t // 4) % 2 == 0:
            spikes_seq[t, 0, 0, :8] = (torch.rand(8, generator=g) > 0.2).float()
        else:
            spikes_seq[t, 1, 0, 8:16] = (torch.rand(8, generator=g) > 0.2).float()
    zw_seq = torch.full((t_len, 4), 0.25)
    targets = torch.tensor([[0 if (t // 4) % 2 == 0 else 1] for t in range(t_len)], dtype=torch.long)

    res = trainer.fit_sequence_sltt(spikes_seq, zw_seq, targets, lr=0.02, epochs=4, accumulate_ticks=True)
    assert res["accumulate_ticks"] is True
    assert float(res["mean_loss_after"]) < float(res["mean_loss_before"])
    assert max(res["fixed_sequence_loss_after"]) < 2.5  # No 8.6-11.7 transition overshoot!

    # Native frame bridge defaults to accumulate_ticks=True and returns NOT_ACCEPTED.
    frames = []
    for t in range(t_len):
        chem = MeshChemicalSnapshot(
            tick_id=100 + t, phase="awake",
            global_state={"ne": 0.3, "ach": 0.5, "p_release": 1.0, "da": 0.5, "da_phasic": 0.5, "f_mod": 1.0},
            zone_state=torch.tensor([[1.0, 0.0, 0.1]] * 4, dtype=torch.float32),
            reference_state={"ne": 0.3, "alpha2a_tonus": 0.0},
        )
        frames.append(ZoneEventFrame(
            tick_id=100 + t, active_zone_ids=(0, 1, 2, 3), zone_weights=zw_seq[t],
            spikes_by_zone=spikes_seq[t], chemistry=chem,
            prediction_error_by_zone=torch.full((4,), 0.1),
        ))
    trainer2 = SLTTFullMeshTrainer(mesh, loop)
    bundle = fit_sltt_from_native_frames(trainer2, frames, targets, epochs=3)
    assert bundle["status"] == "NOT_ACCEPTED"
    assert bundle["metrics"]["accumulate_ticks"] is True
    assert float(bundle["metrics"]["mean_loss_after"]) < float(bundle["metrics"]["mean_loss_before"])


def test_feedforward_pv_threshold_is_zero_below_surge():
    moe_stock = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=64, n_in=16, seed=21)
    moe_thr = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=64, n_in=16, seed=21)
    moe_thr.columns[0].feedforward_pv_gain = 1.5
    moe_thr.columns[0].feedforward_pv_threshold = 100.0  # Unreachable threshold -> exact stock parity!
    g = torch.Generator().manual_seed(7)
    x_ff = torch.rand((1, 16), generator=g) * 0.5
    x_fb = torch.zeros(1, 64)
    out_s = moe_stock.columns[0].step(x_ff=x_ff, x_fb=x_fb, f_mod=1.0, vip_mod=0.35, learn=False)
    out_t = moe_thr.columns[0].step(x_ff=x_ff, x_fb=x_fb, f_mod=1.0, vip_mod=0.35, learn=False)
    assert torch.equal(out_s.s, out_t.s)

    moe_thr.columns[0].feedforward_pv_threshold = -0.5
    with pytest.raises(ValueError, match="feedforward_pv_threshold"):
        moe_thr.columns[0].step(x_ff=x_ff, x_fb=x_fb, f_mod=1.0, vip_mod=0.35, learn=False)


def test_packed_mesh_credit_projection_and_role_drive_guards():
    mesh = CorticalSynapticMesh(n_zones=4, n_population=32, connections_per_source=4, seed=9)
    credit = torch.randn(32, generator=torch.Generator().manual_seed(3))
    out = mesh.project_population_credit_to_zone(credit, 0)
    assert out.shape == (32,) and bool(torch.isfinite(out).all())
    bad_w = mesh.zone_connection_weights.clone()
    bad_w[0, 0, 0] = -0.1
    mesh.zone_connection_weights = bad_w
    with pytest.raises(ValueError, match="invalid targets or weights"):
        mesh.project_population_credit_to_zone(credit, 0)

    moe = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=32, n_in=16, seed=11)
    bad_role = torch.zeros(1, 32)
    bad_role[0, 0] = -1.0
    with pytest.raises(ValueError, match="role_vsa_basal_drive"):
        moe.columns[0].step(
            x_ff=torch.zeros(1, 16), x_fb=torch.zeros(1, 32), f_mod=1.0, vip_mod=0.35,
            learn=False, role_vsa_basal_drive=bad_role,
        )


def test_flat_fallback_min_word_len_opt_in_default_and_validation():
    import inspect
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14

    src = inspect.getsource(ZiwagoPureSynapticDialogueOrganismV14)
    assert "fallback_min_word_len" in src
    assert 'getattr(self, "fallback_min_word_len", 4)' in src


def test_phase7_t4_harness_arms_cpu_smoke():
    pv = bench_feedforward_pv_damping(neurons=32, device=torch.device("cpu"), ticks=6, seed=7)
    assert "stock" in pv and "dc_neg_control_0.5" in pv and "excess_thr1.0_gain0.5" in pv
    sltt = bench_sltt_accumulation(zones=4, neurons=32, device=torch.device("cpu"), seed=7)
    assert "online_lr0.05" in sltt and "accum_lr0.02_ep4" in sltt
    assert math.isfinite(sltt["accum_lr0.02_ep4"]["mean_loss_after"])
