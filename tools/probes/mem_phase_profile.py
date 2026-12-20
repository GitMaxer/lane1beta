#!/usr/bin/env python3
"""Фазовый профайлер памяти Ziwago: где именно уходит RAM при генерации.

Задача прибора — не «сколько всего», а «в какой фазе и в каком атрибуте»:
  * фаза (construct / load / chat) × private, RSS, USS, PSS;
  * пик по всем фазам (фоновый сэмплер 20 мс);
  * перепись тензоров организма с полными путями (топ-40 по размеру);
  * перепись крупнейших ТЕНЗОРОВ дерева состояния (путь → байты).

Запуск ТОЛЬКО через tools/limited_run.py — прибор держит в RAM всю модель.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import psutil  # noqa: E402
import torch  # noqa: E402

_PROCESS = psutil.Process()
_PEAK = {"private": 0.0, "rss": 0.0, "uss": 0.0, "pss": 0.0}
_PHASE = {"name": "init"}
_STOP = threading.Event()


def _mem() -> dict:
    info = _PROCESS.memory_info()
    try:
        full = _PROCESS.memory_full_info()
        uss = float(full.uss)
        pss = float(full.pss)
    except Exception:                                    # noqa: BLE001
        uss = pss = 0.0
    row = {
        "phase": _PHASE["name"],
        "private_gb": round(float(getattr(info, "private", info.rss)) / 1e9, 3),
        "rss_gb": round(float(info.rss) / 1e9, 3),
        "uss_gb": round(uss / 1e9, 3),
        "pss_gb": round(pss / 1e9, 3),
    }
    for key, value in (("private", row["private_gb"]), ("rss", row["rss_gb"]),
                       ("uss", row["uss_gb"]), ("pss", row["pss_gb"])):
        _PEAK[key] = max(_PEAK[key], value)
    return row


def _sampler() -> None:
    while not _STOP.is_set():
        try:
            _mem()
        except Exception:                                # noqa: BLE001
            pass
        _STOP.wait(0.02)


def _census(value, path: str, out: list, seen: set, depth: int = 0, limit: int = 6) -> None:
    """Собрать крупные тензоры с путями (обход ограничен по глубине)."""
    if depth > limit:
        return
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, torch.Tensor):
        size = value.numel() * value.element_size()
        if size >= 512 * 1024:
            out.append((size, path, str(value.dtype), tuple(value.shape)))
        return
    if isinstance(value, dict):
        for key, item in list(value.items())[:300]:
            _census(item, f"{path}.{key}", out, seen, depth + 1, limit)
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(list(value)[:120]):
            _census(item, f"{path}[{index}]", out, seen, depth + 1, limit)
        return
    if hasattr(value, "__dict__") and not isinstance(value, type):
        for key, item in list(vars(value).items())[:120]:
            if callable(item):
                continue
            _census(item, f"{path}.{key}", out, seen, depth + 1, limit)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--questions", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--rows", type=int, default=0,
                        help="сколько первых строк обучающего корпуса брать (0 = без корпуса)")
    parser.add_argument("--census", action="store_true", help="перепись тензоров организма")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    torch.set_num_threads(4)
    rows_log: list[dict] = []
    monitor = threading.Thread(target=_sampler, daemon=True)
    monitor.start()
    report: dict = {"checkpoint": str(args.checkpoint) if args.checkpoint else None}

    try:
        _PHASE["name"] = "imports"
        import ziwago_assistant                            # noqa: F401
        rows_log.append(_mem())

        _PHASE["name"] = "construct"
        from ziwago_assistant import ZiwagoBiologicalSNNAssistant
        assistant = ZiwagoBiologicalSNNAssistant(
            root=ROOT, checkpoint_path=args.checkpoint, workers=1,
            cpu_threads=4, seed=42, runtime_version=20)
        gc.collect()
        rows_log.append(_mem())

        if args.census:
            _PHASE["name"] = "census"
            big: list = []
            _census(assistant.organism, "organism", big, set(), limit=6)
            big.sort(reverse=True)
            report["top_tensors"] = [
                {"path": p, "mb": round(s / 1e6, 2), "dtype": d, "shape": list(sh)}
                for s, p, d, sh in big[:40]
            ]
            report["census_total_gb"] = round(sum(s for s, _, _, _ in big) / 1e9, 3)
            rows_log.append(_mem())

        questions = []
        if args.rows:
            curriculum = Path(r"D:\Ziwago18-storage\data\hf\squad\language_v19_v6_union\train.jsonl")
            for line in curriculum.read_text(encoding="utf-8").splitlines()[: args.rows]:
                if line.strip():
                    questions.append(json.loads(line))
        else:
            questions = [{"prompt": "Who is Beyonce?", "response": "Beyonce is an American singer."}]

        for index, row in enumerate(questions):
            _PHASE["name"] = f"chat_{index}"
            started = time.perf_counter()
            try:
                answer = assistant.chat(str(row["prompt"]), max_tokens=args.max_tokens)
                text = str(answer.get("pure_weight_generated_response", ""))
                err = ""
            except MemoryError:
                text = ""
                err = "MemoryError"
            except Exception as exc:                     # noqa: BLE001
                text = ""
                err = f"{type(exc).__name__}: {exc}"
            sample = _mem()
            sample.update({"index": index, "seconds": round(time.perf_counter() - started, 1),
                           "answer": text[:160], "error": err,
                           "reference": str(row.get("response", ""))[:160]})
            rows_log.append(sample)
    finally:
        _STOP.set()
        monitor.join(timeout=1.0)

    report["phases"] = rows_log
    report["peak"] = {key: round(value, 3) for key, value in _PEAK.items()}
    report["free_ram_gb"] = round(psutil.virtual_memory().available / 1e9, 2)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
