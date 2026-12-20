#!/usr/bin/env python3
"""No-training ordinary-chat route smoke for the new mesh architecture.

This probe intentionally has no checkpoint and performs no learning. Its
purpose is to confirm that ordinary chat reaches the mesh decoder boundary
and reports the expected empty learned vocabulary instead of silently using
an older output path.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    import torch
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    torch.set_num_threads(4)
    started = time.perf_counter()
    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=None, workers=1, cpu_threads=4,
        seed=20261127, auto_load_checkpoint=False, runtime_version=20,
    )
    core = assistant.organism
    loop = core.spiking_language_loop
    before_updates = int(loop.total_updates)
    if assistant.loaded_checkpoint_info or before_updates != 0 or loop.token_ids:
        raise RuntimeError("No-training smoke must start with no checkpoint, updates, or decoder tokens")

    reached_decoder = False
    original = core._language_token_distribution

    def observe_decoder(*args, **kwargs):
        nonlocal reached_decoder
        reached_decoder = True
        return original(*args, **kwargs)

    core._language_token_distribution = observe_decoder
    error = None
    answer = None
    try:
        answer = assistant.chat(
            "Explain briefly how a tide forms.", max_tokens=4)
    except RuntimeError as exc:
        error = str(exc)

    if not reached_decoder:
        raise RuntimeError(
            f"Ordinary chat did not reach the mesh decoder boundary; error={error!r}")
    if loop.total_updates != before_updates:
        raise RuntimeError("chat() changed decoder weights/update count during a no-training smoke")
    expected = "The mesh decoder has no learned vocabulary"
    if answer is None and (error is None or expected not in error):
        raise RuntimeError(f"Unexpected no-training chat result: {error!r}")

    report = {
        "schema": "ziwago.mesh_v3_untrained_chat_smoke.v1",
        "architecture_id": loop.architecture_id,
        "checkpoint_loaded": False,
        "training_performed": False,
        "updates_before_after": [before_updates, int(loop.total_updates)],
        "decoder_vocabulary_size": len(loop.token_ids),
        "ordinary_chat_reached_mesh_decoder": reached_decoder,
        "expected_empty_decoder_behavior": answer is None,
        "chat_error": error,
        "response": (answer or {}).get("pure_weight_generated_response"),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    output = ROOT / "runs" / "mesh_v3_untrained_chat_smoke_20261127.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output": str(output), **report}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
