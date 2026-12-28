#!/usr/bin/env python3
"""Где уходит время одного обучающего шага.

Замер: обучение шло ~23 с на запись — 2500 записей это 16 часов. Прежде чем
сокращать корпус, надо понять, что именно занимает время: если это горячее
место в коде, его правка меняет масштаб всего прогона.

Запуск: python tools/probes/train_step_profile.py [--curriculum train.jsonl] [--records 1]
"""
from __future__ import annotations

import argparse
import cProfile
import io
from itertools import islice
import json
import pstats
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch                                         # noqa: E402

CURRICULUM = Path(r"D:\Ziwago18-storage\data\hf\squad\language_v19_v9_subset2500\train.jsonl")


def load_records(path: Path, limit: int) -> list[dict]:
    """Read only the requested nonempty prefix before building the organism."""
    if type(limit) is not int or limit < 1:
        raise ValueError("record limit must be positive")
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in islice((s for s in source if s.strip()), limit)]
    if not rows:
        raise ValueError("empty curriculum")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curriculum", type=Path, default=CURRICULUM)
    parser.add_argument("--records", type=int, default=1)
    parser.add_argument("--top", type=int, default=25)
    args = parser.parse_args()

    torch.set_num_threads(4)
    records = load_records(args.curriculum, args.records)

    from ziwago_assistant import ZiwagoBiologicalSNNAssistant
    from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair
    started = time.perf_counter()
    assistant = ZiwagoBiologicalSNNAssistant(root=ROOT, checkpoint_path=None, workers=1,
                                            cpu_threads=4, seed=20261116, runtime_version=20)
    core = assistant.organism
    print(json.dumps({"stage": "constructed", "seconds": round(time.perf_counter() - started, 1),
                      "records": len(records)}, ensure_ascii=False), flush=True)

    profiler = cProfile.Profile()
    profiler.enable()
    timings = []
    try:
        for index, item in enumerate(records):
            q_ids = core.encode_text(item["prompt"])
            r_ids = core.encode_text(item["response"])
            t0 = time.perf_counter()
            trained = core.train_wave_with_neuromodulator_reward(
                [TokenizedDialogPair(item["source"], q_ids, r_ids, quality_reward_hint=2.0)], wave_idx=1)
            timings.append({"record": index, "seconds": round(time.perf_counter() - t0, 2),
                            "prompt_tokens": len(q_ids), "response_tokens": len(r_ids),
                            "trained": trained.get("dendritic_pairs_trained")})
            print(json.dumps({"stage": "record", **timings[-1]}, ensure_ascii=False), flush=True)
    finally:
        profiler.disable()
        stream = io.StringIO()
        stats = pstats.Stats(profiler, stream=stream).sort_stats("cumulative")
        stats.print_stats(args.top)
        print(stream.getvalue(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
