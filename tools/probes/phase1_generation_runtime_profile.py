"""Small no-checkpoint profile of ordinary mesh generation and beam overhead.

This probe measures control/runtime cost only. Its tiny untrained fixture is
not suitable for claims about useful generation quality or trained-model speed.
Run via tools/limited_run.py.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from test_v19_spiking_language import tiny_core  # noqa: E402


def profile_case(beam_width: int, branch_factor: int) -> dict[str, object]:
    torch.manual_seed(20261206)
    core = tiny_core()
    readout = core.dendritic_plateau_readout
    for token_id in range(1, 17):
        readout._ensure_token_col(token_id)
    core.spiking_language_loop.ensure_tokens(readout.col_to_tok)

    timing = defaultdict(lambda: {"calls": 0, "seconds": 0.0})

    def instrument(obj, method_name: str, label: str) -> None:
        original = getattr(obj, method_name)

        def wrapped(*args, **kwargs):
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                timing[label]["calls"] += 1
                timing[label]["seconds"] += time.perf_counter() - started

        setattr(obj, method_name, wrapped)

    instrument(core, "export_language_dynamic_state", "language_snapshot_export")
    instrument(core, "load_language_dynamic_state", "language_snapshot_restore")
    instrument(core, "_export_language_generation_transaction_state",
               "generation_transaction_snapshot")
    instrument(core, "_restore_language_generation_transaction_state",
               "generation_transaction_rollback")
    instrument(core, "_language_token_distribution", "token_distribution")
    instrument(core, "_synthesize_neural_beam_search", "neural_beam_search")
    instrument(core, "_restore_selected_beam_state", "selected_beam_restore")

    chemistry_tick_before = int(core.chemistry.tick)
    cortex_tick_before = int(core.moe_cortex.global_clock_tick)
    started = time.perf_counter()
    result = core.pure_neural_generate_response(
        "neurons integrate sensory signals",
        max_tokens=4,
        beam_width=beam_width,
        branch_factor=branch_factor,
    )
    total_seconds = time.perf_counter() - started
    return {
        "fixture": "tiny_untrained_no_checkpoint",
        "beam_width": beam_width,
        "branch_factor": branch_factor,
        "wall_seconds": round(total_seconds, 4),
        "generated_tokens": result.get("generated_tokens_count"),
        "finish_reason": result.get("generation_finish_reason"),
        "selected_beam": result.get("selected_beam_idx"),
        "latency_ms_reported": result.get("latency_ms"),
        "chemistry_ticks_committed": int(core.chemistry.tick) - chemistry_tick_before,
        "cortex_ticks_committed": int(core.moe_cortex.global_clock_tick) - cortex_tick_before,
        "instrumented": {
            name: {
                "calls": int(values["calls"]),
                "seconds": round(float(values["seconds"]), 4),
            }
            for name, values in timing.items()
        },
    }


def main() -> None:
    torch.set_num_threads(1)
    report = {
        "purpose": "runtime-control profile only; no quality inference",
        "cases": [profile_case(1, 1), profile_case(3, 2)],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
