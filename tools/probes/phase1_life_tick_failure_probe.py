"""Inject a late organism-tick failure and report which owners advanced.

Run only through tools/limited_run.py. This is a diagnostic probe, not a
passing regression: until tick transactions are designed, partial advancement
is measured explicitly instead of asserted as desired behavior.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from test_v19_spiking_language import tiny_core  # noqa: E402


def main() -> None:
    core = tiny_core()
    core.enable_integrated_organism()
    life = core.life
    x = torch.full((64,), 0.2)
    before = {
        "chemistry_tick": int(core.chemistry.tick),
        "cortex_tick": int(core.moe_cortex.global_clock_tick),
        "action_context": life.action_context.clone(),
        "phase_events": list(life.phase_events),
    }

    def fail_after_chemistry_advance(*_args, **_kwargs):
        raise RuntimeError("injected failure after chemistry and thalamic update")

    life._update_limbic = fail_after_chemistry_advance
    caught = None
    try:
        life.tick(core, x)
    except RuntimeError as exc:
        caught = f"{type(exc).__name__}: {exc}"

    print(json.dumps({
        "injected_exception": caught,
        "chemistry_tick_before": before["chemistry_tick"],
        "chemistry_tick_after": int(core.chemistry.tick),
        "cortex_tick_before": before["cortex_tick"],
        "cortex_tick_after": int(core.moe_cortex.global_clock_tick),
        "action_context_changed": not torch.equal(before["action_context"], life.action_context),
        "phase_events_changed": before["phase_events"] != life.phase_events,
        "partial_tick_detected": int(core.chemistry.tick) != int(core.moe_cortex.global_clock_tick),
    }, indent=2))


if __name__ == "__main__":
    main()
