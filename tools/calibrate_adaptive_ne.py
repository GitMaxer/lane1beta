"""Калибровка адаптивного LC-NE: подбор (lo, hi) порогов энтропии на одном val-потоке.

Запускает adaptive-режим `step_live` с разными `adaptive_ne_entropy_lo/hi` и сравнивает
val_ppl и среднюю долю спайков с фиксированными NE (из reports/adaptive_ne_val_v3.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from eval_adaptive_ne import _load, _run_mode  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    raw = np.fromfile(args.val, dtype=np.uint16)
    tokens = raw[: args.tokens + 1].astype("int64")
    device = torch.device(args.device)
    model = _load(args.checkpoint, args.device)

    variants = [
        {"lo": 2.6, "hi": 4.6, "ema": 0.9},
        {"lo": 2.4, "hi": 4.2, "ema": 0.9},
        {"lo": 2.2, "hi": 3.8, "ema": 0.9},
    ]
    results = []
    for v in variants:
        model.cfg = replace(
            model.cfg,
            adaptive_ne_entropy_lo=v["lo"], adaptive_ne_entropy_hi=v["hi"],
            adaptive_ne_ema=v["ema"], adaptive_ne_min=0.3, adaptive_ne_max=1.0,
        )
        r = _run_mode(model, tokens, seq_len=args.seq_len, mode="adaptive", ne=0.3, device=device)
        r["variant"] = v
        print(json.dumps(r, ensure_ascii=False), flush=True)
        results.append(r)

    summary = {"checkpoint": args.checkpoint, "val": args.val,
               "tokens": int(len(tokens) - 1), "results": results}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("written", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
