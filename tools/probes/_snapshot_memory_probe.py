"""Сколько памяти экономит лёгкий снимок (на реальном организме).

Полный снимок клонирует каждую матрицу >= 4 МБ. Лёгкий — нет: в read-only
оценке они не меняются. Здесь суммируется РОВНО тот объём, который раньше
клонировался (и который теперь не клонируется).
"""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _mem():
    import psutil
    proc = psutil.Process(os.getpid())
    info = proc.memory_info()
    return info.rss / 1e9, proc.memory_full_info().private / 1e9


def main() -> int:
    torch.set_num_threads(1)
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant
    t0 = time.perf_counter()
    assistant = ZiwagoBiologicalSNNAssistant(root=ROOT, checkpoint_path=None, workers=1,
                                            cpu_threads=4, seed=42, runtime_version=20)
    core = assistant.organism
    gc.collect()
    rss0, priv0 = _mem()
    print(f"organism built in {time.perf_counter() - t0:.1f}s: "
          f"RSS={rss0:.2f} GB, private={priv0:.2f} GB")

    versions = {}
    t0 = time.perf_counter()
    light = core.export_runtime_state(reuse_tensors=True, versions=versions)
    gc.collect()
    rss1, priv1 = _mem()
    reused_bytes = sum(t.numel() * t.element_size() for t, _ in versions.values())
    biggest = sorted((t.numel() * t.element_size() for t, _ in versions.values()), reverse=True)[:5]
    print(f"light snapshot: {time.perf_counter() - t0:.1f}s, "
          f"RSS +{rss1 - rss0:.2f} GB, private +{priv1 - priv0:.2f} GB")
    print(f"tensors NOT cloned: {len(versions)}, total {reused_bytes / 1e9:.2f} GB "
          f"(this is what the full snapshot used to copy)")
    print("top sizes (MB): " + ", ".join(f"{b / 1e6:.0f}" for b in biggest))
    del light
    gc.collect()

    # Пик памяти во время чата (снаружи evaluation_context).
    rss2, priv2 = _mem()
    t0 = time.perf_counter()
    answer = assistant.chat("Who is Beyonce?", max_tokens=16)
    gc.collect()
    rss3, priv3 = _mem()
    print(f"chat: {time.perf_counter() - t0:.1f}s, "
          f"RSS {rss2:.2f} -> {rss3:.2f} GB, private {priv2:.2f} -> {priv3:.2f} GB")
    print(f"answer kind={answer.get('generation_kind')} "
          f"text={str(answer.get('pure_weight_generated_response'))[:120]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
