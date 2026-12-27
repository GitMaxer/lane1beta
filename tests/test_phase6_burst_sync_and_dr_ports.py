"""Tests for Phase 6: disynaptic feedforward PV damping, packed SLL/integrated syncs,
compact LocalProjector roundtrip, TDR pool-C provenance, and DualHippocampus vote ancestry.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from test_v21_tdr import TinyEncoder
from tools.probes.t4_phase12_ablation import bench_feedforward_pv_damping
from ziwago.cognition.language.local_projector import LocalProjector
from ziwago.cognition.language.tdr import TokenCandidateIndex
from ziwago.config import HippocampusCfg
from ziwago.cortex.moe_cortex import MeshChemicalSnapshot, SparselyGatedCorticalMoE, ZoneEventFrame
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.memory.dual_hippocampus import DualHippocampus


def test_feedforward_pv_inhibition_dampens_onset_burst():
    moe_off = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=64, n_in=16, seed=13)
    moe_on = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=64, n_in=16, seed=13)
    moe_on.columns[0].feedforward_pv_gain = 4.0
    g = torch.Generator().manual_seed(29)
    x_ff = torch.abs(torch.randn((1, 16), generator=g)) * 4.0
    x_fb = torch.zeros(1, 64)
    out_off = moe_off.columns[0].step(x_ff=x_ff, x_fb=x_fb, f_mod=1.0, vip_mod=0.35, learn=False)
    out_on = moe_on.columns[0].step(x_ff=x_ff, x_fb=x_fb, f_mod=1.0, vip_mod=0.35, learn=False)
    rate_off = float(out_off.s.float().mean().item())
    rate_on = float(out_on.s.float().mean().item())
    assert rate_on <= rate_off
    # Invalid negative gain must fail loudly.
    moe_on.columns[0].feedforward_pv_gain = -1.0
    with pytest.raises(ValueError, match="feedforward_pv_gain"):
        moe_on.columns[0].step(x_ff=x_ff, x_fb=x_fb, f_mod=1.0, vip_mod=0.35, learn=False)


def test_sll_packed_frame_counts_exact_and_eventless_zeroing():
    moe = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=64, n_in=16, seed=7)
    loop = SpikingLanguageLoop(moe, seed=9)
    loop.ensure_tokens([10, 20, 30])
    chem = MeshChemicalSnapshot(
        tick_id=1, phase="awake",
        global_state={"ne": 0.3, "ach": 0.5, "p_release": 1.0, "da": 0.5, "da_phasic": 0.5, "f_mod": 1.0},
        zone_state=torch.tensor([[1.0, 0.0, 0.1]] * 2, dtype=torch.float32),
        reference_state={"ne": 0.3, "alpha2a_tonus": 0.0},
    )
    sp1 = torch.zeros(2, 1, 64)
    sp1[0, 0, :5] = 1.0
    sp2 = torch.zeros(2, 1, 64)
    chem2 = MeshChemicalSnapshot(
        tick_id=2, phase="awake",
        global_state={"ne": 0.3, "ach": 0.5, "p_release": 1.0, "da": 0.5, "da_phasic": 0.5, "f_mod": 1.0},
        zone_state=torch.tensor([[1.0, 0.0, 0.1]] * 2, dtype=torch.float32),
        reference_state={"ne": 0.3, "alpha2a_tonus": 0.0},
    )
    pat1 = moe.synaptic_mesh.integrate(sp1, torch.tensor([0.5, 0.5]), chem, tick_id=1)
    pat2 = moe.synaptic_mesh.integrate(sp2, torch.tensor([0.5, 0.5]), chem2, tick_id=2)
    f1 = ZoneEventFrame(
        tick_id=1, active_zone_ids=(0, 1), zone_weights=torch.tensor([0.5, 0.5]),
        spikes_by_zone=sp1, chemistry=chem, mesh_activity=pat1.activity,
        mesh_winner_zones=pat1.winner_zone, mesh_final_source=pat1.final_source,
    )
    f2 = ZoneEventFrame(
        tick_id=2, active_zone_ids=(0, 1), zone_weights=torch.tensor([0.5, 0.5]),
        spikes_by_zone=sp2, chemistry=chem2, mesh_activity=pat2.activity,
        mesh_winner_zones=pat2.winner_zone, mesh_final_source=pat2.final_source,
    )
    co = SimpleNamespace(
        zone_event_frames=(f1, f2),
        active_expert_ids=[0, 1],
        gating_weights=torch.tensor([0.5, 0.5]),
    )
    scores = loop.predict(co, [10, 20, 30])
    assert scores.shape == (3,) and bool(torch.isfinite(scores).all())
    assert loop.last_zonal_spike_count == 5
    assert loop.last_zonal_source_mask_count == 5
    assert loop.last_zonal_source_mask_any is True
    assert loop.last_spike_nonzero is True


def test_local_projector_compact_roundtrip_lossless():
    moe = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=64, n_in=16, seed=3)
    loop = SpikingLanguageLoop(moe, seed=5)
    vocab = list(range(100, 300))
    loop.ensure_tokens(vocab)
    acc = LocalProjector(loop.d_features, vocab, ridge=1e-2)
    g = torch.Generator().manual_seed(17)
    feats = torch.randn(12, loop.d_features, generator=g)
    tgts = torch.tensor([105, 110, 115, 120, 105, 130, 140, 110, 150, 160, 170, 180], dtype=torch.long)
    fresh = torch.ones(12, dtype=torch.bool)
    assert acc.observe_batch(feats, tgts, fresh) == 12

    compact = acc.export_compact_state()
    assert compact["schema"] == "ziwago.local-projector-compact.v1"
    assert compact["active_columns"].numel() == 10
    assert compact["cross_support"].shape == (loop.d_features, 10)
    # Must be strictly smaller than dense [d_features, 200].
    assert compact["cross_support"].numel() < acc.cross.numel()

    restored = LocalProjector.from_compact_state(loop, compact, pending=True)
    assert torch.equal(restored.gram, acc.gram)
    assert torch.equal(restored.cross, acc.cross)
    assert torch.equal(restored.counts, acc.counts)

    # Corrupt unsupported column -> must raise loudly.
    acc.cross[0, 0] = 1.0
    with pytest.raises(ValueError, match="unsupported column"):
        acc.export_compact_state()


def test_tdr_capture_pool_provenance():
    enc = TinyEncoder()
    idx = TokenCandidateIndex(enc)
    tokens = list(range(10))
    prop_default = idx.propose(torch.ones(4), [0], tokens, budget=5, pool_c=3, pool_c_scores={7: 2.0, 2: 1.0})
    assert "pool_c_rank_contributions" not in prop_default.report

    prop = idx.propose(
        torch.ones(4), [0], tokens, budget=5, pool_c=3,
        pool_c_scores={7: 2.0, 2: 1.0}, pool_c_prior=1.5,
        capture_pool_provenance=True,
    )
    contrib = prop.report["pool_c_rank_contributions"]
    assert isinstance(contrib, dict)
    assert 7 in contrib and contrib[7] == pytest.approx(1.5)
    assert 2 in contrib and contrib[2] == pytest.approx(0.75)
    assert set(contrib.keys()).issubset(set(prop.report["context_scores"].keys()))


def test_dual_hippocampus_capture_vote_ancestry():
    q = torch.randn(64, generator=torch.Generator().manual_seed(3))
    dual = DualHippocampus(HippocampusCfg(n_ec=32, n_dg=96, n_ca3=64), input_dim=64, seed=9)
    h = dual.episodic
    h.vsa_dht.next_ep_id = 17
    ec = torch.randn(1, 32, generator=torch.Generator().manual_seed(7))
    dg = h.dg_code(ec)
    ca3 = torch.relu(dg @ h.w_dg_ca3.T)
    h.ca3_store(ca3)
    h.ca3_store(ca3)
    dual.store_episode(
        ec, dg, ca3, error=0, uncertainty=0,
        language_payload={"key": "train-1", "query": q, "target_ids": [7, 3]},
    )
    recall = SimpleNamespace(**dual.verify(ec))
    votes_def, status_def, diag_def = dual.language_evidence(recall, q, [], return_diagnostics=True)
    assert status_def == "supported" and 7 in votes_def
    assert "vote_owner_episode_ids" not in diag_def

    votes, status, diag = dual.language_evidence(
        recall, q, [], return_diagnostics=True, capture_vote_ancestry=True
    )
    assert status == status_def and votes == votes_def
    assert diag["vote_owner_episode_ids"][7] == [17]
    assert diag["vote_owner_episode_ids"][3] == [17]


def test_bench_feedforward_pv_damping_cpu_smoke():
    res = bench_feedforward_pv_damping(neurons=32, device=torch.device("cpu"), ticks=6, seed=11)
    assert "stock" in res and "excess_thr2.0_gain1.5" in res
    assert 0.0 <= res["excess_thr2.0_gain1.5"]["peak_rate"] <= 1.0
