#!/usr/bin/env python3
"""Проверка: учится ли банк после снятия «бюджетного затора».

Замер 16.11: `bank_memory_budget_rejections: 1579` при `bank_token_updates: 0` —
бюджет банка (8 МБ) исчерпывался весами за два вопроса, и все обновления
отклонялись. Здесь прогоняются несколько обучающих волн подряд и проверяется,
что обновления продолжаются и ридеаут растёт.

Запуск: python tools/probes/bank_budget_probe.py [--waves 6]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch                                         # noqa: E402

CURRICULUM = Path(r"D:\Ziwago18-storage\data\hf\squad\language_v19_v6_union\train.jsonl")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                    # noqa: BLE001
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waves", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(4)

    from ziwago.organism import flat
    from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair

    organism = flat.ZiwagoPureSynapticDialogueOrganismV14(root=ROOT, seed=20261116)
    readout = organism.dendritic_plateau_readout
    router = readout.bank_router
    records = [json.loads(line) for line in
               CURRICULUM.read_text(encoding="utf-8").splitlines() if line.strip()]

    print(json.dumps({"budget_mb": round(router.memory_budget_bytes / 1e6, 2),
                      "usage_mb_before": round(router.memory_usage_bytes / 1e6, 3),
                      "domains_before": len(router.domains)}, ensure_ascii=False), flush=True)

    totals = {"bank_token_updates": 0, "bank_token_rejections": 0,
              "bank_memory_budget_rejections": 0, "readout_token_updates": 0,
              "bank_update_tokens_selected": 0, "bank_gradient_entries_selected": 0}
    for index, record in enumerate(records[: args.waves]):
        q_ids = organism.encode_text(record["prompt"])
        r_ids = organism.encode_text(record["response"])
        trained = organism.train_wave_with_neuromodulator_reward(
            [TokenizedDialogPair(record["source"], q_ids, r_ids, quality_reward_hint=2.0)],
            wave_idx=index + 1)
        for key in totals:
            totals[key] += int(trained.get(key, 0) or 0)
        print(json.dumps({
            "wave": index + 1,
            "usage_mb": round(router.memory_usage_bytes / 1e6, 3),
            "domains": len(router.domains),
            "bank_entries": sum(len(bank) for bank in router.banks),
            "bank_token_updates": trained.get("bank_token_updates"),
            "bank_memory_budget_rejections": trained.get("bank_memory_budget_rejections"),
            "readout_token_updates": trained.get("readout_token_updates"),
            "w_dend_out_abs_max": float(readout.w_dend_out.abs().max()),
            "w_dend_out_norm": float(readout.w_dend_out.norm()),
        }, ensure_ascii=False), flush=True)

    print(json.dumps({"totals": totals,
                      "usage_mb": round(router.memory_usage_bytes / 1e6, 3),
                      "domains": len(router.domains),
                      "w_dend_out_abs_max": float(readout.w_dend_out.abs().max()),
                      "w_dend_out_norm": float(readout.w_dend_out.norm())},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
