#!/usr/bin/env python3
"""Что вырастает в организме за время генерации.

Замер 16.11: на восстановленном кандидате генерация добирает +2.6 ГБ и
падает по лимиту RAM, а на свежем организме — +33 МБ (свежая модель отвечает
шаблоном отказа и не доходит до вывода). Здесь снимается перечень всех
тензоров организма до и после генерации и выводится разница: новые и
увеличившиеся.

Запуск: python tools/probes/generation_growth.py [--checkpoint <путь>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import psutil                                         # noqa: E402
import torch                                         # noqa: E402

_PROCESS = psutil.Process()


def private_gb() -> float:
    return float(getattr(_PROCESS.memory_info(), "private", 0)) / 1e9


def inventory(root) -> dict:
    found: dict[str, int] = {}
    seen: set[int] = set()

    def walk(value, path: str, depth: int = 0) -> None:
        if depth > 8 or id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, torch.Tensor):
            found[path] = value.numel() * value.element_size()
            return
        if isinstance(value, dict):
            for key, item in list(value.items())[:400]:
                walk(item, f"{path}.{key}", depth + 1)
            return
        if isinstance(value, (list, tuple, set)):
            for index, item in enumerate(list(value)[:200]):
                walk(item, f"{path}[{index}]", depth + 1)
            return
        if hasattr(value, "__dict__") and not isinstance(value, type):
            for key, item in list(vars(value).items())[:200]:
                if callable(item):
                    continue
                walk(item, f"{path}.{key}", depth + 1)

    walk(root, "organism")
    return found


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                    # noqa: BLE001
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--prompt", default="Who managed the Destiny's Child group?")
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()

    torch.set_num_threads(4)
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant
    assistant = ZiwagoBiologicalSNNAssistant(root=ROOT, checkpoint_path=args.checkpoint,
                                            workers=1, cpu_threads=4, seed=20261116,
                                            runtime_version=20)
    core = assistant.organism
    before = inventory(core)
    private_before = private_gb()
    print(json.dumps({"stage": "ready", "private_gb": round(private_before, 3),
                      "tensors": len(before)}, ensure_ascii=False), flush=True)

    answer = ""
    error = ""
    traceback_text = ""
    try:
        result = assistant.chat(args.prompt, max_tokens=args.max_tokens)
        answer = str(result.get("pure_weight_generated_response", ""))[:200]
    except Exception as exc:                            # noqa: BLE001
        import traceback
        error = f"{type(exc).__name__}: {exc}"
        traceback_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    private_after = private_gb()
    after = inventory(core)
    new_paths = {path: size for path, size in after.items() if path not in before}
    grown = {path: (before[path], size) for path, size in after.items()
             if path in before and size != before[path]}
    gone = {path: size for path, size in before.items() if path not in after}
    ranked_new = sorted(new_paths.items(), key=lambda item: -item[1])[:25]
    ranked_grown = sorted(grown.items(), key=lambda item: -abs(item[1][1] - item[1][0]))[:25]
    print(json.dumps({
        "stage": "done",
        "private_before_gb": round(private_before, 3),
        "private_after_gb": round(private_after, 3),
        "delta_gb": round(private_after - private_before, 3),
        "answer": answer, "error": error,
        "traceback": traceback_text[-4000:],
        "new_tensors_count": len(new_paths),
        "new_total_mb": round(sum(new_paths.values()) / 1e6, 2),
        "largest_new": [{"path": path, "mb": round(size / 1e6, 3)}
                        for path, size in ranked_new],
        "grown": [{"path": path, "from_mb": round(old / 1e6, 3), "to_mb": round(new / 1e6, 3)}
                  for path, (old, new) in ranked_grown],
        "removed_tensors": len(gone),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
