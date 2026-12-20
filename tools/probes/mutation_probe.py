#!/usr/bin/env python3
"""Два вопроса одним прибором.

A) Какие КРУПНЫЕ тензоры реально меняются при генерации и при read-only оценке?
   (нужно, чтобы «лёгкий» снимок не лгал: переиспользовать можно только то,
   что не меняется.)
B) Откуда берётся +3 ГБ при восстановлении чекпоинта — по атрибутам.

Запуск только через tools/limited_run.py.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import psutil                                        # noqa: E402
import torch                                         # noqa: E402

_PROCESS = psutil.Process()
BIG = 512 * 1024


def private_gb() -> float:
    return float(getattr(_PROCESS.memory_info(), "private", _PROCESS.memory_info().rss)) / 1e9


def rss_gb() -> float:
    return float(_PROCESS.memory_info().rss) / 1e9


def walk_tensors(value, path: str, out: dict, seen: set, depth: int = 0) -> None:
    if depth > 7:
        return
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, torch.Tensor):
        out.setdefault(id(value), (value, path))
        return
    if isinstance(value, dict):
        for key, item in list(value.items())[:400]:
            walk_tensors(item, f"{path}.{key}", out, seen, depth + 1)
        return
    if isinstance(value, (list, tuple, set)):
        for index, item in enumerate(list(value)[:200]):
            walk_tensors(item, f"{path}[{index}]", out, seen, depth + 1)
        return
    if hasattr(value, "__dict__") and not isinstance(value, type):
        for key, item in list(vars(value).items())[:200]:
            if callable(item):
                continue
            walk_tensors(item, f"{path}.{key}", out, seen, depth + 1)


def snapshot_versions(root) -> dict:
    found: dict = {}
    walk_tensors(root, "organism", found, set())
    return {tid: (tensor, path, int(tensor._version)) for tid, (tensor, path) in found.items()}


def changed(before: dict, after: dict) -> list:
    rows = []
    for tid, (tensor, path, version) in before.items():
        entry = after.get(tid)
        if entry is None:
            continue
        if int(tensor._version) != version:
            size = tensor.numel() * tensor.element_size()
            rows.append({"path": path, "mb": round(size / 1e6, 3), "dtype": str(tensor.dtype),
                         "shape": list(tensor.shape), "big": size >= BIG})
    rows.sort(key=lambda row: -row["mb"])
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    torch.set_num_threads(4)
    report: dict = {}

    from ziwago_assistant import ZiwagoBiologicalSNNAssistant
    started = time.perf_counter()
    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=args.checkpoint, workers=1, cpu_threads=4,
        seed=42, runtime_version=20)
    organism = assistant.organism
    gc.collect()
    report["after_construct"] = {"private_gb": round(private_gb(), 3), "rss_gb": round(rss_gb(), 3),
                                 "seconds": round(time.perf_counter() - started, 1)}

    # A1: что меняется при обычной генерации
    before = snapshot_versions(organism)
    t0 = time.perf_counter()
    try:
        answer = assistant.chat("Who is Beyonce?", max_tokens=16)
        err = ""
    except Exception as exc:                            # noqa: BLE001
        answer = {}
        err = f"{type(exc).__name__}: {exc}"
    gen_changed = changed(before, snapshot_versions(organism))
    report["generation"] = {"seconds": round(time.perf_counter() - t0, 1), "error": err,
                            "answer": str(answer.get("pure_weight_generated_response", ""))[:120],
                            "changed_tensors": len(gen_changed),
                            "changed_big_tensors": [row for row in gen_changed if row["big"]][:40],
                            "changed_top": gen_changed[:25]}

    # A2: что меняется в read-only оценке (evaluation_context)
    before = snapshot_versions(organism)
    t0 = time.perf_counter()
    eval_err = ""
    try:
        with organism.evaluation_context():
            organism.compute_stimulus_vec64(organism.encode_text("Who is Beyonce?"))
    except Exception as exc:                            # noqa: BLE001
        eval_err = f"{type(exc).__name__}: {exc}"
    eval_changed = changed(before, snapshot_versions(organism))
    report["evaluation_context"] = {"seconds": round(time.perf_counter() - t0, 1), "error": eval_err,
                                    "changed_tensors": len(eval_changed),
                                    "changed_big_tensors": [row for row in eval_changed if row["big"]][:40],
                                    "changed_top": eval_changed[:25]}

    gc.collect()
    report["after_all"] = {"private_gb": round(private_gb(), 3), "rss_gb": round(rss_gb(), 3)}
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
