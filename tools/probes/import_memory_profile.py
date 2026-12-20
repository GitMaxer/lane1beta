#!/usr/bin/env python3
"""Разбор памяти на импортах: сколько стоит каждый этап импорта.

Причина: фаза `imports` в mem_phase_profile даёт 1.46 ГБ private — это налог,
который платится в каждом прогоне ДО того, как появилась модель.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import psutil  # noqa: E402

_PROCESS = psutil.Process()


def mem() -> dict:
    info = _PROCESS.memory_info()
    return {"private_gb": round(float(getattr(info, "private", info.rss)) / 1e9, 3),
            "rss_gb": round(float(info.rss) / 1e9, 3)}


def main() -> int:
    rows = [{"stage": "python_start", **mem()}]

    import numpy                                    # noqa: F401
    rows.append({"stage": "numpy", **mem()})

    import torch                                    # noqa: F401
    rows.append({"stage": "torch", **mem()})

    import ziwago.organism.flat                     # noqa: F401
    rows.append({"stage": "ziwago.organism.flat", **mem()})

    import ziwago_assistant                         # noqa: F401
    rows.append({"stage": "ziwago_assistant", **mem()})

    rows.append({"stage": "final", **mem()})
    print(json.dumps({"phases": rows,
                      "project_modules": len([n for n in sys.modules if n.startswith("ziwago")]),
                      "torch_threads": torch.get_num_threads()},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
