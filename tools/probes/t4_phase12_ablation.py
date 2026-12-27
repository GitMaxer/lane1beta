"""T4 paired ablation harness for Phase 1 / 1b / 2 opt-in innovations.

Runs strictly isolated, synthetic-or-supplied micro-benchmarks and causal checks
on the exact organism components without modifying any production checkpoint or
deploying weights. Designed to be executed directly on a Colab/Kaggle T4 GPU:

    python -m tools.probes.t4_phase12_ablation --device cuda --neurons 1024 --zones 16
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Any

import torch

from ziwago.chemistry.volume import VolumeTransmission
from ziwago.cognition.language.stop_gate import StopDecisionGate
from ziwago.cortex.moe_cortex import (
    MeshChemicalSnapshot,
    SparselyGatedCorticalMoE,
)
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.organism.physiology import OrganismPhysiology, PhysiologyConfig
from ziwago.organism.trainer_handoff import physics_core_sha256, runtime_source_sha256


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _move_tree_to_device(obj: Any, device: torch.device) -> None:
    """Move all tensor attributes directly owned by ``obj`` onto ``device``."""
    for key, val in list(vars(obj).items()):
        if isinstance(val, torch.Tensor):
            setattr(obj, key, val.to(device=device))


def bench_mesh_arm(
    *,
    zones: int,
    neurons: int,
    device: torch.device,
    ticks: int,
    seed: int,
    competition_mode: str = "wta",
    integration_mode: str = "max",
    timescale_banks=None,
    nonstructural_update_mode: str = "row_reject",
    sparse_projection: bool = False,
) -> dict[str, Any]:
    from ziwago.cortex.moe_cortex import CorticalSynapticMesh

    mesh = CorticalSynapticMesh(
        n_zones=zones,
        n_population=neurons,
        seed=seed,
        nonstructural_update_mode=nonstructural_update_mode,
        competition_mode=competition_mode,
        integration_mode=integration_mode,
        timescale_banks=timescale_banks,
    )
    if device.type != "cpu":
        _move_tree_to_device(mesh, device)
    gen = torch.Generator(device="cpu").manual_seed(seed + 100)
    spikes_seq = [(torch.rand((zones, 1, neurons), generator=gen) > 0.96).float().to(device) for _ in range(ticks)]
    # Make final ticks quiet to test memory persistence vs no_mesh_winner_event.
    for i in range(max(1, ticks // 4)):
        spikes_seq[-(i + 1)].zero_()
    weights = torch.full((zones,), 1.0 / zones, device=device)
    zone_state = torch.tensor([[1.0, 0.0, 0.1]] * zones, dtype=torch.float32, device=device)
    eventful = 0
    active_fracs = []
    _sync(device)
    t0 = time.perf_counter()
    for t, sp in enumerate(spikes_seq, start=1):
        chem = MeshChemicalSnapshot(
            tick_id=t,
            phase="awake",
            global_state={"ne": 0.3, "ach": 0.6, "p_release": 1.0, "da": 0.5, "da_phasic": 0.5, "f_mod": 1.0},
            zone_state=zone_state,
            reference_state={"ne": 0.3, "alpha2a_tonus": 0.0},
        )
        pat = mesh.integrate(
            spikes_by_zone=sp,
            zone_weights=weights,
            chemistry=chem,
            tick_id=t,
            sparse_projection=sparse_projection,
        )
        eventful += int((pat.final_source >= 0).any().item())
        active_fracs.append(float((pat.activity > 0).float().mean().item()))
    _sync(device)
    elapsed_ms = (time.perf_counter() - t0) * 1e3 / max(1, ticks)
    return {
        "competition_mode": competition_mode,
        "integration_mode": integration_mode,
        "timescale_banks": list(timescale_banks) if timescale_banks else None,
        "nonstructural_update_mode": nonstructural_update_mode,
        "sparse_projection": sparse_projection,
        "ms_per_tick": round(elapsed_ms, 4),
        "eventful_fraction": round(eventful / max(1, ticks), 4),
        "mean_active_fraction": round(sum(active_fracs) / max(1, len(active_fracs)), 4),
        "quiet_tail_active_fraction": round(active_fracs[-1], 4),
    }


def bench_sll_logit_scale(device: torch.device, seed: int) -> dict[str, Any]:
    # Generate on CPU with deterministic CPU generator, then move to target device
    # (passing a CPU generator with device='cuda' raises RuntimeError on CUDA).
    gen = torch.Generator(device="cpu").manual_seed(seed + 7)
    x = torch.randn(516, generator=gen).to(device)
    x = x / x.norm().clamp_min(1e-12) * (5.0 ** 0.5)
    w = torch.randn(516, 4096, generator=gen).to(device)
    w = w / w.norm(dim=0, keepdim=True).clamp_min(1e-12)
    # Align target column 0 with x to measure the true S^515 hypersphere probability ceiling.
    w[:, 0] = x / x.norm().clamp_min(1e-12)
    target = 0
    results = {}
    for beta in (1.0, 4.0, 8.0, 16.0):
        logits = beta * (x @ w)
        nll = float(-torch.log_softmax(logits, dim=0)[target].item())
        prob = float(torch.softmax(logits, dim=0)[target].item())
        results[f"beta_{beta:g}"] = {"target_nll": round(nll, 4), "target_prob": round(prob, 6)}
    return results


def bench_physiology_deadzone() -> dict[str, Any]:
    out = {}
    for mode in ("hard_threshold", "smooth_pressure"):
        phys = OrganismPhysiology(
            n_zones=4,
            cfg=PhysiologyConfig(plasticity_deadzone_mode=mode, plasticity_pressure_taper=0.10),
        )
        load = torch.full((4,), 0.70, dtype=torch.float64)
        zero_gate_awake = 0
        awake_ticks = 0
        for _ in range(300):
            bundle = phys.advance(load, dt_ms=100.0)
            if phys.phase == "awake":
                awake_ticks += 1
                if bundle["f_mod"] == 0.0:
                    zero_gate_awake += 1
        out[mode] = {
            "awake_samples": awake_ticks,
            "awake_zero_fmod_samples": zero_gate_awake,
            "final_phase": phys.phase,
            "final_process_s": round(phys.process_s, 4),
        }
    return out


def bench_volume_no_tail() -> dict[str, Any]:
    res = {}
    for mode in ("peak_normalized", "hill"):
        vol = VolumeTransmission(n=64, no_tau=1000.0, ltp_field_mode=mode, no_hill_k=0.05)
        ca = torch.zeros(64)
        sp = torch.zeros(64)
        ca[32] = 10.0
        sp[32] = 1.0
        vol.step(ca, sp, dt_ms=1.0)
        p0 = float(vol.ltp_field().max().item())
        vol.step(torch.zeros(64), torch.zeros(64), dt_ms=10000.0)
        p10 = float(vol.ltp_field().max().item())
        res[mode] = {"after_1ms": round(p0, 6), "after_10s_source_free": round(p10, 6)}
    return res


def bench_stop_gate(seed: int) -> dict[str, Any]:
    gate = StopDecisionGate(d_features=516, learning_rate=0.2, temperature=4.0, seed=seed)
    gen = torch.Generator().manual_seed(seed + 19)
    d_cont = torch.randn(516, generator=gen)
    d_cont /= d_cont.norm()
    d_stop = torch.randn(516, generator=gen)
    d_stop /= d_stop.norm()
    p_before = (gate.stop_probability(d_cont), gate.stop_probability(d_stop))
    for _ in range(10):
        gate.learn(d_cont, is_stop=False)
        gate.learn(d_stop, is_stop=True)
    p_after = (gate.stop_probability(d_cont), gate.stop_probability(d_stop))
    return {"before_cont_stop": p_before, "after_cont_stop": p_after}


def bench_mesh_learn_vectorize(*, zones: int, neurons: int, device: torch.device, ticks: int, seed: int) -> dict[str, Any]:
    from ziwago.cortex.moe_cortex import CorticalSynapticMesh

    out = {}
    gen = torch.Generator(device="cpu").manual_seed(seed + 211)
    credit_cpu = torch.randn(ticks, neurons, generator=gen) * 0.1
    z_cpu = [torch.rand((zones, neurons, 4), generator=gen) for _ in range(ticks)]
    r_cpu = [torch.rand((neurons, 4), generator=gen) for _ in range(ticks)]
    gains = [0.7 + 0.02 * (i % 15) for i in range(ticks)]
    credit = credit_cpu.to(device)
    z_tr = [t.to(device) for t in z_cpu]
    r_tr = [t.to(device) for t in r_cpu]
    for flag in (False, True):
        mesh = CorticalSynapticMesh(n_zones=zones, n_population=neurons, seed=seed)
        if device.type != "cpu":
            _move_tree_to_device(mesh, device)
        mesh.vectorize_learn_ticks = flag
        _sync(device)
        t0 = time.perf_counter()
        upd = mesh.learn(
            credit, dopamine=0.7,
            eligibility_by_tick=z_tr,
            recurrent_eligibility_by_tick=r_tr,
            recurrent_plasticity_gain_by_tick=gains,
        )
        _sync(device)
        out[f"vectorize_{flag}"] = {
            "ms": round((time.perf_counter() - t0) * 1e3, 4),
            "update_norm": round(float(upd), 6),
        }
    return out


def bench_csr_vs_dense(*, neurons: int, device: torch.device, seed: int) -> dict[str, Any]:
    from ziwago.core.synapse import GenesisSynapse, USSynapseCfg, _branch_kernel

    if device.type != "cuda":
        return {"skipped": "cpu_device"}
    syn = GenesisSynapse(n_pre=neurons, n_post=neurons, cfg=USSynapseCfg(), seed=seed)
    _move_tree_to_device(syn, device)
    kernel = _branch_kernel(neurons, device)
    gen = torch.Generator(device="cpu").manual_seed(seed + 307)
    pos = (torch.rand((4, neurons), generator=gen) > 0.90).float().to(device)
    out = {}
    for use_csr in (True, False):
        syn.use_csr_gpu = use_csr
        # Warmup
        _ = syn._cooperative_drive_gpu(pos, kernel)
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(16):
            _ = syn._cooperative_drive_gpu(pos, kernel)
        _sync(device)
        out[f"use_csr_gpu_{use_csr}"] = {"ms_per_call": round((time.perf_counter() - t0) * 1e3 / 16.0, 4)}
    return out


def bench_feedforward_pv_damping(*, neurons: int, device: torch.device, ticks: int, seed: int) -> dict[str, Any]:
    """Compare stock delayed-only PV vs DC shunt (negative control) vs excess-only surge clamp."""
    arms = (
        ("stock", 0.0, 0.0),
        ("dc_neg_control_0.5", 0.5, 0.0),
        ("excess_thr1.0_gain0.5", 0.5, 1.0),
        ("excess_thr1.5_gain1.0", 1.0, 1.5),
        ("excess_thr2.0_gain1.5", 1.5, 2.0),
    )
    out = {}
    for label, gain, thr in arms:
        moe = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=neurons, n_in=64, seed=seed)
        col = moe.columns[0]
        if device.type != "cpu":
            from ziwago.organism.flat import _move_runtime_tree
            _move_runtime_tree(col, device)
        col.feedforward_pv_gain = gain
        col.feedforward_pv_threshold = thr
        gen = torch.Generator(device="cpu").manual_seed(seed + 401)
        x_ff = torch.abs(torch.randn((1, 64), generator=gen)).to(device) * 2.5
        x_fb = torch.zeros((1, neurons), device=device)
        rates = []
        silent_ticks = 0
        burst_ticks = 0
        for _ in range(ticks):
            co = col.step(x_ff=x_ff, x_fb=x_fb, f_mod=1.0, vip_mod=0.35, learn=False)
            r = float(co.s.float().mean().item())
            rates.append(r)
            if r == 0.0:
                silent_ticks += 1
            if r > 0.5:
                burst_ticks += 1
        out[label] = {
            "gain": gain,
            "threshold": thr,
            "mean_rate": round(sum(rates) / max(1, len(rates)), 4),
            "peak_rate": round(max(rates) if rates else 0.0, 4),
            "silent_ticks": silent_ticks,
            "burst_gt50_ticks": burst_ticks,
        }
    return out


def bench_sltt_accumulation(*, zones: int, neurons: int, device: torch.device, seed: int) -> dict[str, Any]:
    """Compare online per-tick AdamW (old) vs full-sequence accumulated SLTT on alternating targets."""
    from ziwago.cortex.moe_cortex import CorticalSynapticMesh
    from ziwago.cortex.sltt_mesh_trainer import SLTTFullMeshTrainer

    out = {}
    t_len = 16
    gen = torch.Generator(device="cpu").manual_seed(seed + 503)
    spikes_seq = (torch.rand((t_len, zones, 1, neurons), generator=gen) > 0.92).float().to(device)
    zw_seq = torch.full((t_len, zones), 1.0 / zones, device=device)
    # Mirror Dot's alternating 4-tick windows: 0,0,0,0, 1,1,1,1, 0,0,0,0, 1,1,1,1.
    targets = torch.tensor([[0 if (t // 4) % 2 == 0 else 1] for t in range(t_len)], dtype=torch.long, device=device)
    for label, accum, lr, epochs in (
        ("online_lr0.05", False, 0.05, 1),
        ("accum_lr0.01_ep1", True, 0.01, 1),
        ("accum_lr0.02_ep4", True, 0.02, 4),
    ):
        mesh = CorticalSynapticMesh(n_zones=zones, n_population=neurons, seed=seed)
        moe = SparselyGatedCorticalMoE(n_columns=zones, neurons_per_column=neurons, n_in=16, seed=seed)
        loop = SpikingLanguageLoop(moe, seed=seed + 1)
        loop.ensure_tokens([10, 20, 30])
        trainer = SLTTFullMeshTrainer(mesh, loop).to(device)
        res = trainer.fit_sequence_sltt(spikes_seq, zw_seq, targets, lr=lr, epochs=epochs, accumulate_ticks=accum)
        out[label] = {
            "mean_loss_before": round(float(res["mean_loss_before"]), 5),
            "mean_loss_after": round(float(res["mean_loss_after"]), 5),
            "delta": round(float(res["mean_loss_after"]) - float(res["mean_loss_before"]), 5),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--zones", type=int, default=16)
    parser.add_argument("--neurons", type=int, default=1024)
    parser.add_argument("--ticks", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    device = torch.device(args.device)
    report = {
        "device": str(device),
        "runtime_source_sha256": runtime_source_sha256(),
        "physics_core_sha256": physics_core_sha256(),
        "mesh_arms": [
            bench_mesh_arm(zones=args.zones, neurons=args.neurons, device=device, ticks=args.ticks, seed=args.seed),
            bench_mesh_arm(
                zones=args.zones, neurons=args.neurons, device=device, ticks=args.ticks, seed=args.seed,
                competition_mode="coincidence_top2", integration_mode="gated_blend",
                timescale_banks=(0.35, 0.65, 0.85, 0.96), nonstructural_update_mode="exponentiated",
            ),
            bench_mesh_arm(
                zones=args.zones, neurons=args.neurons, device=device, ticks=args.ticks, seed=args.seed,
                sparse_projection=True,
            ),
        ],
        "mesh_learn_vectorize": bench_mesh_learn_vectorize(
            zones=args.zones, neurons=args.neurons, device=device, ticks=min(16, args.ticks), seed=args.seed
        ),
        "csr_vs_dense_gpu": bench_csr_vs_dense(neurons=args.neurons, device=device, seed=args.seed),
        "sll_logit_scale_sensitivity": bench_sll_logit_scale(device, args.seed),
        "physiology_deadzone": bench_physiology_deadzone(),
        "feedforward_pv_damping": bench_feedforward_pv_damping(
            neurons=args.neurons, device=device, ticks=min(32, args.ticks), seed=args.seed
        ),
        "sltt_accumulation": bench_sltt_accumulation(
            zones=min(8, args.zones), neurons=min(256, args.neurons), device=device, seed=args.seed
        ),
        "volume_no_tail": bench_volume_no_tail(),
        "stop_gate_separability": bench_stop_gate(args.seed),
        "note": "Isolated component probe; does not claim live G3 generation or assimilation.",
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
