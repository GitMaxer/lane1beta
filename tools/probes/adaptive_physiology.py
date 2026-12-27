"""Small opt-in checks. No checkpoint, external trainer or network.

PYTHONPATH=.:tests python tools/probes/adaptive_physiology.py --native-fixture
--device applies only to the 16 x 1024 synthetic source-path measurement.
"""
from __future__ import annotations

import argparse
import json
import random
from statistics import median
import time
from types import SimpleNamespace

import numpy as np
import torch

from ziwago.organism.integrated import IntegratedOrganism, IntegrationConfig

FIELDS = ("no", "h2s", "ecb_field", "attract_dur", "last_eject")


@torch.no_grad()
def volume_cost(device):
    """Include input assembly and actuator distribution. Exclude cortex."""
    rng = torch.Generator().manual_seed(727)
    cols = [SimpleNamespace(
        pyr=SimpleNamespace(ca=torch.rand(1, 1024, generator=rng).to(device)),
        _last_s=(torch.rand(1, 1024, generator=rng) < .02).float().to(device))
        for _ in range(16)]
    core = SimpleNamespace(moe_cortex=SimpleNamespace(columns=cols))
    paths = [IntegratedOrganism(16, 64, 1024, cfg=IntegrationConfig(
        compact_volume_sources_enabled=flag)) for flag in (False, True)]
    for path in paths:
        path.volume.kernel = path.volume.kernel.to(device)
    routes = [SimpleNamespace(active_expert_ids=[i, (i+9) % 16]) for i in range(16)]

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    def compare():
        for key in FIELDS:
            a, b = [getattr(path.volume, key) for path in paths]
            if a.dtype != b.dtype or not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                raise RuntimeError(f"mismatch in {key}")

    for route in routes:
        sites = [path._distribute_volume_fields(core, route) for path in paths]
        compare()
    times = [[], []]
    for trial in range(12):
        for arm in ((0, 1) if trial % 2 == 0 else (1, 0)):
            sync()
            start = time.perf_counter_ns()
            for route in routes:
                paths[arm]._distribute_volume_fields(core, route)
            sync()
            times[arm].append((time.perf_counter_ns() - start) / len(routes) / 1000)
        compare()
    dense, packed = map(median, times)
    return dict(device=device, source_sites=sites, compare_points=28,
                exact_fields=list(FIELDS), median_us=[dense, packed],
                dense_over_compact=dense/packed, block_us_per_tick=times)


def native_fixture():
    from test_v19_spiking_language import tiny_core
    from ziwago.app.data import TokenizedDialogPair
    from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256

    random.seed(19)
    np.random.seed(19)
    torch.manual_seed(19)
    c = tiny_core()
    cfg = IntegrationConfig(delayed_reward_enabled=True, role_contrast_enabled=True,
                            energy_routing_enabled=True, fragile_replay_enabled=True,
                            compact_volume_sources_enabled=True)
    c.enable_integrated_organism(config=cfg)
    c._neuromod_reference = c._raw_neuromod_gains()
    pairs = [TokenizedDialogPair("lab", [i, j], [i, j]) for i, j in ((1, 3), (3, 1))]
    report = c.train_wave_with_neuromodulator_reward(pairs)
    rows = [s["token_credit_receipts"] for s in report["pair_training_statuses"]]
    ticks = [pair[0]["adaptive_credit"]["tick"] for pair in rows]
    stored = [drive for record in c.life.replay for zone in record["exposure"]["zones"].values()
              for drive in zone["drives"].values()]
    snapshot = c.export_runtime_state()
    before = data_sha256(snapshot)
    arms = {}
    for mode in ("control", "role", "reward", "both"):
        c.load_runtime_state(snapshot, remove_missing_attributes=True)
        if data_sha256(c.export_runtime_state()) != before:
            raise RuntimeError("arm restore mismatch")
        arm = {}
        if mode in ("role", "both"):
            arm["pair"] = c.life.learn_role_pair(c, *ticks)
        if mode in ("reward", "both"):
            arm["reward"] = c.life.settle_delayed_reward(c, ticks[0], 0.5)
        arm_hash = data_sha256(c.export_runtime_state())
        for release in (False, True):
            teacher, free = [], []
            for prompt in ("neurons sensory", "sensory neurons",
                           "signals neurons sensory", "signals sensory neurons"):
                reference = " ".join(prompt.split()[-2:])
                with c.evaluation_context():
                    # Ordinary teacher scoring does not release fast ALIF
                    # adaptation. Measure that intervention separately.
                    if release:
                        c.moe_cortex.release_fast_spike_adaptation()
                    scores = c.teacher_forced_likelihood(
                        prompt, reference, native_trace_diagnostics=True)
                if not scores["available"]:
                    raise RuntimeError(scores["reason"])
                positions = [{key: row[key] for key in ("gold_token_id", "predicted_token_id",
                             "physical_tick_ids", "decision_status", "target_nll", "correct_top1")}
                             for row in scores["token_rank_trace"]]
                teacher.append(dict(prompt=prompt, reference=reference, positions=positions,
                                    ticks=scores["measured_physical_ticks"],
                                    eos={key: scores["termination"].get(key) for key in
                                         ("decision_status", "correct", "target_nll", "physical_tick_ids")}))
                if data_sha256(c.export_runtime_state()) != arm_hash:
                    raise RuntimeError("teacher evaluation leaked state")
                with c.evaluation_context():
                    out = c.pure_neural_generate_response(
                        prompt, max_tokens=4, use_ngrams=False, release_adaptation=release)
                    free.append(dict(prompt=prompt, text=out["pure_weight_generated_response"],
                                     finish=out["generation_finish_reason"]))
                if data_sha256(c.export_runtime_state()) != arm_hash:
                    raise RuntimeError("evaluation leaked state")
            arm["release_on" if release else "release_off"] = dict(teacher=teacher, free=free)
        arms[mode] = arm
    c.load_runtime_state(snapshot, remove_missing_attributes=True)
    after = data_sha256(c.export_runtime_state())
    if before != after:
        raise RuntimeError("final restore mismatch")
    return dict(device="cpu", seed=19, synthetic_token_swap=True, ticks=c.chemistry.tick,
                trial_status=[[r["loss_status"] for r in p] for p in rows],
                drives=len(stored), equal_row_drives=sum(d.shape[0] == 1 for d in stored),
                drive_bytes=sum(d.numel() * d.element_size() for d in stored),
                dense_bytes=sum(32 * d.shape[1] * d.element_size() for d in stored),
                arms=arms, arm_results_sha256=data_sha256(arms),
                runtime_source_sha256=runtime_source_sha256(), before=before, after=after)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--native-fixture", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = dict(torch_version=str(torch.__version__), g3=False,
                  volume_16x1024=volume_cost(args.device))
    if args.native_fixture:
        result["flat_2x32"] = native_fixture()
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
