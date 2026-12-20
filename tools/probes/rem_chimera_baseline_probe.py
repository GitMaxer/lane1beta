#!/usr/bin/env python3
"""Small synthetic null/control for Hippocampus.rem_recombine similarity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus


def _one_sample(seed: int, *, correlated: bool, episode_count: int,
                ec_dim: int, noise_sd: float) -> dict:
    cfg = HippocampusCfg(n_ec=ec_dim, n_dg=128, n_ca3=64)
    hippo = Hippocampus(cfg, seed=seed)
    generator = torch.Generator().manual_seed(seed + 100_003)
    base = torch.randn(1, ec_dim, generator=generator)
    for _ in range(episode_count):
        if correlated:
            ec = base + noise_sd * torch.randn(1, ec_dim, generator=generator)
        else:
            ec = torch.randn(1, ec_dim, generator=generator)
        dg = hippo.dg_code(ec)
        ca3 = torch.relu(dg @ hippo.w_dg_ca3.t())
        hippo.store_episode(ec, dg, ca3, error=0.6, uncertainty=0.3)
    result = hippo.rem_recombine()
    return {
        "seed": seed,
        "similarity": float(result["rem_chimera_similarity"]),
        "fresh_episodes": int(result["fresh_episodes"]),
        "old_episodes": int(result["old_episodes"]),
        "interleaved_pairs": int(result["interleaved_pairs"]),
    }


def _summary(samples: list[dict]) -> dict:
    values = [sample["similarity"] for sample in samples]
    ordered = sorted(values)
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "p05": ordered[max(0, int(0.05 * (len(ordered) - 1)))],
        "p95": ordered[min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))],
        "values": values,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--ec-dim", type=int, default=64)
    parser.add_argument("--noise-sd", type=float, default=0.05)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.seeds < 2 or args.episodes < 2 or args.ec_dim < 2 or args.noise_sd <= 0:
        parser.error("seeds/episodes/ec-dim must be >=2 and noise-sd must be positive")

    started = time.perf_counter()
    random_samples = [_one_sample(seed, correlated=False, episode_count=args.episodes,
                                  ec_dim=args.ec_dim, noise_sd=args.noise_sd)
                      for seed in range(args.seeds)]
    correlated_samples = [_one_sample(seed + 10_000, correlated=True,
                                      episode_count=args.episodes, ec_dim=args.ec_dim,
                                      noise_sd=args.noise_sd)
                          for seed in range(args.seeds)]
    result = {
        "schema": "ziwago.rem_chimera_baseline.v1",
        "method": "Hippocampus.rem_recombine on synthetic EC episode banks",
        "random_condition": "independent standard-normal EC vectors",
        "positive_control": "one shared standard-normal EC prototype plus iid Gaussian noise",
        "ec_dim": args.ec_dim,
        "episodes_per_bank": args.episodes,
        "noise_sd_positive_control": args.noise_sd,
        "random": _summary(random_samples),
        "positive_control": _summary(correlated_samples),
        "random_samples": random_samples,
        "positive_control_samples": correlated_samples,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "caveat": "Synthetic null; compare directionally because trained EC codes may not be iid Gaussian.",
    }
    output = args.report or (ROOT / "runs" / "swr_nrem_gate_probe"
                             / f"rem_chimera_baseline_{time.time_ns()}.json")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items()
                      if not key.endswith("_samples")}, ensure_ascii=False, indent=2))
    print(f"report_path={output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
