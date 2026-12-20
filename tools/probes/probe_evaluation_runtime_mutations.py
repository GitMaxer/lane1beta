"""Run one live SNN tick inside frozen evaluation and report rollback failures.

This probe intentionally uses a fresh organism: it isolates runtime mutation
from checkpoint compatibility and training admission. Heavy use must go through
``tools/limited_run.py``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ziwago_assistant import ZiwagoBiologicalSNNAssistant


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    torch.set_num_threads(2)
    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=None, workers=1, cpu_threads=2,
        seed=args.seed, runtime_version=20, auto_load_checkpoint=False,
    )
    core = assistant.organism
    vector = torch.ones(core.life.n_input, dtype=torch.float32) * 0.1
    with assistant.evaluation_context():
        result = core.life.present_fast(core, vector, concepts=["evaluation", "probe"])
    print(json.dumps({
        "status": "ok",
        "active_expert_ids": [int(value) for value in result.active_expert_ids],
        "spike_count": int(torch.count_nonzero(result.combined_spikes).item()),
        "chemistry_tick": int(core.chemistry.time_ms),
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
