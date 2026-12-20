#!/usr/bin/env python3
"""Атрибуция аллокаций памяти при генерации (torch profiler, profile_memory).

Замер 16.11: генерация на восстановленном кандидате добирает +4.6 ГБ
при том, что перечень живых тензоров организма НЕ меняется (новых 3 штуки
на 0.11 МБ). Значит приватная память растёт от аллокационного шума —
миллионов временных матриц, которые аллокатор не возвращает в ОС.

Здесь снимается профиль с включённым учётом памяти и печатается top
операций по выделенной памяти.

Запуск: python tools/probes/generation_memory_profile.py [--checkpoint <путь>]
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


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                    # noqa: BLE001
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--prompt", default="Who managed the Destiny's Child group?")
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--rows", type=int, default=18)
    args = parser.parse_args()

    torch.set_num_threads(4)
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant
    assistant = ZiwagoBiologicalSNNAssistant(root=ROOT, checkpoint_path=args.checkpoint,
                                            workers=1, cpu_threads=4, seed=20261116,
                                            runtime_version=20)

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                profile_memory=True, record_shapes=True) as profiler:
        try:
            assistant.chat(args.prompt, max_tokens=args.max_tokens)
        except Exception as exc:                        # noqa: BLE001
            print(json.dumps({"stage": "chat_error", "error": f"{type(exc).__name__}: {exc}"},
                             ensure_ascii=False), flush=True)

    events = profiler.key_averages()
    rows = []
    for event in events:
        rows.append({
            "key": event.key,
            "count": int(event.count),
            "cpu_ms": round(float(event.cpu_time_total), 1),
            "self_cpu_ms": round(float(event.self_cpu_time_total), 1),
            "alloc_mb": round(float(event.cpu_memory_usage) / 1e6, 3),
        })
    rows.sort(key=lambda row: -row["alloc_mb"])
    print(json.dumps({"stage": "profile", "top_by_allocation": rows[: args.rows]},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
