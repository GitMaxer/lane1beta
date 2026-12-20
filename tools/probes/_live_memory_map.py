"""Где в ЖИВОМ организме лежит память — по атрибутам верхнего уровня.

Цель: найти те структуры, которые держат дубликаты тренировочных буферов
(элигибилити, tag, spine_age, si_* … по 4.2 МБ на синапс).
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def tensor_bytes(value, seen=None, depth=0):
    """Сумма байт тензоров под объектом (без повторного обхода общих объектов)."""
    if seen is None:
        seen = set()
    if id(value) in seen:
        return 0
    seen.add(id(value))
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(v, seen, depth + 1) for v in list(value.values())[:2000])
    if isinstance(value, (list, tuple, set)):
        return sum(tensor_bytes(v, seen, depth + 1) for v in list(value)[:2000])
    if hasattr(value, "__dict__"):
        return sum(tensor_bytes(v, seen, depth + 1)
                   for k, v in list(vars(value).items())[:300] if not callable(v))
    return 0


def main() -> int:
    torch.set_num_threads(1)
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant
    assistant = ZiwagoBiologicalSNNAssistant(root=ROOT, checkpoint_path=None, workers=1,
                                            cpu_threads=4, seed=42, runtime_version=20)
    core = assistant.organism
    gc.collect()
    rows = []
    for name, value in list(vars(core).items()):
        if callable(value):
            continue
        size = tensor_bytes(value)
        if size > 1e6:
            rows.append((size, name, type(value).__name__))
    rows.sort(reverse=True)
    total = sum(size for size, _, _ in rows)
    print(f"атрибутов с тензорами > 1 MB: {len(rows)}, суммарно {total / 1e9:.2f} GB")
    for size, name, kind in rows[:18]:
        print(f"  {size / 1e9:6.3f} GB  {name} ({kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
