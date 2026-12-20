#!/usr/bin/env python3
"""Хронометраж ПОЛНОГО шага записи тренера (не только обучающей волны).

Изолированный замер обучающей волны дал 47 с на запись, а тренер тратит
~140 с. Разница — в шагах ВОКРУГ волны: токенизация, SDR-контекст,
физиология. Здесь каждый шаг меряется отдельно.

Запуск: python tools/probes/train_record_timing.py [--records 3]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch                                         # noqa: E402

CURRICULUM = Path(r"D:\Ziwago18-storage\data\hf\squad\language_v19_v10_focused\train.jsonl")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=int, default=3)
    args = parser.parse_args()

    torch.set_num_threads(4)
    records = [json.loads(line) for line in CURRICULUM.read_text(encoding="utf-8").splitlines() if line.strip()]

    from ziwago_assistant import ZiwagoBiologicalSNNAssistant
    from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair

    assistant = ZiwagoBiologicalSNNAssistant(root=ROOT, checkpoint_path=None, workers=1,
                                            cpu_threads=4, seed=20261116, runtime_version=20)
    core = assistant.organism
    runtime = assistant
    readout = core.dendritic_plateau_readout

    totals: dict[str, float] = {}
    for index, item in enumerate(records[: args.records]):
        t0 = time.perf_counter()
        q_ids = core.encode_text(item["prompt"])
        t1 = time.perf_counter()
        r_ids = core.encode_text(item["response"])
        t2 = time.perf_counter()
        sdr = readout._compute_cortical_sdr2048(q_ids + r_ids, normalize=False)
        t3 = time.perf_counter()
        trained = core.train_wave_with_neuromodulator_reward(
            [TokenizedDialogPair(item["source"], q_ids, r_ids, quality_reward_hint=2.0)], wave_idx=1)
        t4 = time.perf_counter()
        steps = {"encode_prompt": t1 - t0, "encode_response": t2 - t1,
                 "sdr": t3 - t2, "train_wave": t4 - t3}
        for key, value in steps.items():
            totals[key] = totals.get(key, 0.0) + value
        print(json.dumps({"stage": "record", "index": index,
                          "prompt_tokens": len(q_ids), "response_tokens": len(r_ids),
                          **{key: round(value, 2) for key, value in steps.items()},
                          "total": round(t4 - t0, 2),
                          "trained": trained.get("dendritic_pairs_trained")},
                         ensure_ascii=False), flush=True)
    count = max(1, min(args.records, len(records)))
    print(json.dumps({"stage": "totals",
                      **{key: round(value / count, 2) for key, value in totals.items()},
                      "mean_total": round(sum(totals.values()) / count, 2)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
