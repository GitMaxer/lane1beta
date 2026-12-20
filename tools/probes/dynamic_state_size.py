#!/usr/bin/env python3
"""Сколько памяти стоит один снимок динамического состояния луча.

Замер 16.11: генерация на восстановленном кандидате добирает +2.6 ГБ, тогда
как на свежем организме — +33 МБ (свежая модель отказывается отвечать и луч
не запускается). Луч-поиск на каждом токене каждого луча делает
export/load_language_dynamic_state. Здесь измеряется размер одного такого
снимка и перечисляются самые крупные его части.

Запуск: python tools/probes/dynamic_state_size.py [--checkpoint <путь>]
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


def tensor_bytes(value, path: str, out: list, seen: set, depth: int = 0) -> None:
    if depth > 8:
        return
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, torch.Tensor):
        size = value.numel() * value.element_size()
        if size >= 256 * 1024:
            out.append((size, path, str(value.dtype), list(value.shape)))
        return
    if isinstance(value, dict):
        for key, item in list(value.items())[:400]:
            tensor_bytes(item, f"{path}.{key}", out, seen, depth + 1)
        return
    if isinstance(value, (list, tuple, set)):
        for index, item in enumerate(list(value)[:200]):
            tensor_bytes(item, f"{path}[{index}]", out, seen, depth + 1)
        return
    if hasattr(value, "__dict__") and not isinstance(value, type):
        for key, item in list(vars(value).items())[:200]:
            if callable(item):
                continue
            tensor_bytes(item, f"{path}.{key}", out, seen, depth + 1)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                    # noqa: BLE001
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    torch.set_num_threads(4)
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant
    assistant = ZiwagoBiologicalSNNAssistant(root=ROOT, checkpoint_path=args.checkpoint,
                                            workers=1, cpu_threads=4, seed=20261116,
                                            runtime_version=20)
    core = assistant.organism
    state = core.export_language_dynamic_state()
    big: list = []
    tensor_bytes(state, "state", big, set())
    big.sort(reverse=True)
    total = sum(size for size, _, _, _ in big)
    print(json.dumps({
        "dynamic_state_tensors": len(big),
        "dynamic_state_mb": round(total / 1e6, 2),
        "largest": [{"path": path, "mb": round(size / 1e6, 3), "dtype": dtype, "shape": shape}
                    for size, path, dtype, shape in big[:25]],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
