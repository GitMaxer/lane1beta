#!/usr/bin/env python3
"""Сколько стоит шаг коры: полный биологический контур против прямого шага.

Замер 16.11 на обученном кандидате (v20):
  * одиночный луч: 93.5 с на 64 токена  → 1.46 с на токен;
  * нейро-луч 3×3: 266–433 с на вопрос.
Эталон v16 (Ziwago-main8): 1.7 с на ВЕСЬ ответ → ~0.03 с на токен.

Гипотеза: в v20 каждый шаг коры идёт через `life.present()` (таламус → TRN →
AST/GW → мета-голова → критичность → реле → колонки), а в старой линии
генерация звала `moe_cortex.step(..., learn=False)` напрямую.

Замер: python tools\\probes\\cortical_step_cost.py --checkpoint <путь> --steps 20
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch                                         # noqa: E402


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                    # noqa: BLE001
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(6)

    from ziwago_assistant import ZiwagoBiologicalSNNAssistant
    assistant = ZiwagoBiologicalSNNAssistant(root=ROOT, checkpoint_path=args.checkpoint,
                                            workers=1, cpu_threads=6, seed=20261116,
                                            runtime_version=20)
    core = assistant.organism
    print(json.dumps({"stage": "loaded"}, ensure_ascii=False), flush=True)

    x = core.compute_stimulus_vec64(core.encode_text("Who managed the Destiny's Child group?"))

    # Сначала полный биологический контур: прямой шаг коры двигает общий клок,
    # и после него контур падает с проверкой «часы должны идти вперёд».
    t0 = time.perf_counter()
    for _ in range(args.steps):
        core._cortical_step(x)
    contour = (time.perf_counter() - t0) / args.steps

    # Прямой шаг коры (как в старой линии).
    core.moe_cortex.homeostatic_expert_theta.zero_()
    t0 = time.perf_counter()
    for _ in range(args.steps):
        core.moe_cortex.step(x_in=x, domain_tag=None, f_mod=1.0, learn=False, k_active=2)
    direct = (time.perf_counter() - t0) / args.steps

    print(json.dumps({
        "stage": "summary",
        "steps": args.steps,
        "direct_moe_step_seconds": round(direct, 4),
        "life_contour_step_seconds": round(contour, 4),
        "ratio": round(contour / max(1e-9, direct), 1),
        "extrapolated_64_tokens_direct_s": round(direct * 64, 1),
        "extrapolated_64_tokens_contour_s": round(contour * 64, 1),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
