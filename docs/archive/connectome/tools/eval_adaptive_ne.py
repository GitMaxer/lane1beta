"""Анти-театральная проверка адаптивного тонического LC-NE в Mode B.

Сравнивает на одном и том же валидационном потоке (val.bin, uint16):
  * fixed NE=0.3 (нейтральный baseline)
  * fixed NE=0.65
  * fixed NE=1.0 (оптимум Yerkes–Dodson по val_ppl из docs/STATUS.md)
  * adaptive NE (контроллер по EMA предиктивной энтропии, causal)

Метрики: NLL/ppl на токен, средняя доля ненулевых спайков по зонам, средняя
абсолютная величина спайков (метаболический прокси), средний/финальный NE.

Usage:
    python -m docs.archive.connectome.tools.eval_adaptive_ne --checkpoint runs/connectome/enru16k_large_v3.pt \
        --val runs/connectome_data/enru16k_clean_v3/val.bin --tokens 2048 \
        --device cuda --out reports/adaptive_ne_val_v3.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from docs.archive.connectome.config import ChemModulation  # noqa: E402
from docs.archive.connectome.model import SpikingConnectome  # noqa: E402


def _load(ckpt_path: str, device: str) -> SpikingConnectome:
    data = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = SpikingConnectome.from_checkpoint(data, device)
    model.eval()
    return model


def _run_mode(model: SpikingConnectome, tokens: np.ndarray, *, seq_len: int,
              mode: str, ne: float, device: torch.device) -> dict:
    base_chem = ChemModulation(ach=0.7, ne=ne, ht=0.3)
    nll_sum = 0.0
    n_tok = 0
    rate_sum = 0.0
    rate_n = 0
    abs_sum = 0.0
    ne_vals = []
    ents = []
    t0 = time.perf_counter()
    adaptive = mode == "adaptive"
    n_windows = max(1, (len(tokens) - 1) // seq_len)
    with torch.no_grad():
        for w in range(n_windows):
            chunk = tokens[w * seq_len:(w + 1) * seq_len + 1]
            if len(chunk) < 2:
                break
            state = model.init_state(1, chem=base_chem)
            # Первый токен окна: только разогрев состояния (без NLL).
            for i in range(len(chunk) - 1):
                tid = int(chunk[i])
                nxt = int(chunk[i + 1])
                chem = None if adaptive else base_chem
                logits, state, info = model.step_live(
                    tid, state, chem=chem, adaptive_ne=adaptive,
                )
                logp = torch.log_softmax(logits[0].float(), dim=-1)
                nll_sum += float(-logp[nxt].item())
                n_tok += 1
                rates = info["zone_spike_rates"]
                rate_sum += sum(rates.values()) / max(1, len(rates))
                rate_n += 1
                ne_vals.append(float(info["ne_used"]))
                ents.append(float(info["entropy"]))
                del logits, logp, info
    elapsed = time.perf_counter() - t0
    ents_t = torch.tensor(ents, dtype=torch.float32) if ents else torch.zeros(1)
    return {
        "mode": mode,
        "ne": ne,
        "tokens": n_tok,
        "val_nll": nll_sum / max(1, n_tok),
        "val_ppl": math.exp(nll_sum / max(1, n_tok)),
        "mean_zone_spike_rate": rate_sum / max(1, rate_n),
        "mean_ne": sum(ne_vals) / max(1, len(ne_vals)),
        "min_ne": min(ne_vals) if ne_vals else None,
        "max_ne": max(ne_vals) if ne_vals else None,
        "entropy_mean": float(ents_t.mean().item()),
        "entropy_p10": float(torch.quantile(ents_t, 0.10).item()),
        "entropy_p50": float(torch.quantile(ents_t, 0.50).item()),
        "entropy_p90": float(torch.quantile(ents_t, 0.90).item()),
        "elapsed_s": elapsed,
        "tok_per_s": n_tok / elapsed if elapsed > 0 else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    raw = np.fromfile(args.val, dtype=np.uint16)
    tokens = raw[: args.tokens + 1].astype("int64")
    model = _load(args.checkpoint, args.device)
    print(f"model loaded; cfg d_model={model.cfg.d_model} spike_only={model.cfg.spike_only}; "
          f"val tokens={len(tokens) - 1}", flush=True)

    results = []
    for mode, ne in (("fixed", 0.3), ("fixed", 0.65), ("fixed", 1.0), ("adaptive", 0.3)):
        r = _run_mode(model, tokens, seq_len=args.seq_len, mode=mode, ne=ne, device=device)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        results.append(r)

    base = results[0]
    adapt = results[-1]
    summary = {
        "checkpoint": args.checkpoint,
        "val": args.val,
        "tokens": int(len(tokens) - 1),
        "seq_len": args.seq_len,
        "config": {
            "adaptive_ne_min": model.cfg.adaptive_ne_min,
            "adaptive_ne_max": model.cfg.adaptive_ne_max,
            "adaptive_ne_entropy_lo": model.cfg.adaptive_ne_entropy_lo,
            "adaptive_ne_entropy_hi": model.cfg.adaptive_ne_entropy_hi,
            "adaptive_ne_ema": model.cfg.adaptive_ne_ema,
        },
        "results": results,
        "adaptive_vs_fixed_0.3": {
            "ppl_ratio": adapt["val_ppl"] / base["val_ppl"],
            "spike_rate_ratio": adapt["mean_zone_spike_rate"] / max(1e-12, base["mean_zone_spike_rate"]),
        },
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"written {args.out}")
    print(json.dumps(summary["adaptive_vs_fixed_0.3"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
