"""Проверить, удаляется ли ленивая телеметрия `_last_*` при восстановлении."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from test_v19_spiking_language import tiny_core  # noqa: E402


def main() -> int:
    torch.set_num_threads(1)
    core = tiny_core()
    core.enable_integrated_organism()
    x = torch.ones(64) * 0.2
    before = core.export_runtime_state()
    print("в снимке _last_hippo:", "_last_hippo" in str(before))
    for _ in range(core.life.cfg.ticks_per_token):
        core.life.tick(core, x)
    live = [k for k in vars(core.life) if k.startswith("_last_")]
    print("после тиков у life есть:", live)
    core.load_runtime_state(before)
    live_after = [k for k in vars(core.life) if k.startswith("_last_")]
    print("после restore у life осталось:", live_after)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
