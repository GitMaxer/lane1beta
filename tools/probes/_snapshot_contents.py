"""Что реально лежит в runtime-снимке (по объёму) — карта для оптимизации памяти."""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def walk(value, path="core", out=None):
    if out is None:
        out = []
    if isinstance(value, torch.Tensor):
        out.append((path, value.numel() * value.element_size()))
        return out
    if isinstance(value, dict):
        for key, sub in value.items():
            walk(sub, f"{path}.{key}", out)
        return out
    if isinstance(value, (list, tuple)):
        for index, sub in enumerate(value):
            walk(sub, f"{path}[{index}]", out)
        return out
    return out


def main() -> int:
    torch.set_num_threads(1)
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant
    assistant = ZiwagoBiologicalSNNAssistant(root=ROOT, checkpoint_path=None, workers=1,
                                            cpu_threads=4, seed=42, runtime_version=20)
    core = assistant.organism
    gc.collect()
    state = core.export_runtime_state()
    rows = walk(state)
    rows.sort(key=lambda r: -r[1])
    total = sum(size for _, size in rows)
    print(f"тензоров в снимке: {len(rows)}, суммарно {total / 1e9:.2f} GB")
    print("ТОП-18 по объёму:")
    for path, size in rows[:18]:
        print(f"  {size / 1e6:9.1f} MB  {path[:110]}")
    del state
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
