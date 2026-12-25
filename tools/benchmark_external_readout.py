#!/usr/bin/env python3
"""Compare sequential SLL readout fitting with explicit external minibatches.

Default synthetic algebra fixture is a cheap smoke test, not a live SNN claim.
Real feature-cache mode requires the exact base checkpoint and verified capture
cache, trains only `train16/shift_on`, and evaluates untouched heldout8 branches.
Neither mode writes weights, modifies a production organism or claims BPTT.
For heavy real-checkpoint runs use tools/limited_run.py on Windows.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.cognition.language.external_readout import fit_external_readout


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _synthetic(seed, classes, rows):
    """Native readout shape, intentionally not captured physiological evidence."""
    generator = torch.Generator().manual_seed(seed)
    loop = SpikingLanguageLoop(SimpleNamespace(n_columns=2, neurons_per_column=128), seed=seed)
    loop.ensure_tokens(list(range(100, 100 + classes)))
    prototypes = torch.nn.functional.normalize(torch.randn(classes, loop.d_features, generator=generator))
    def make(n):
        labels = torch.arange(n) % classes
        x = torch.nn.functional.normalize(prototypes[labels] +
                                           .03 * torch.randn(n, loop.d_features, generator=generator))
        return x, torch.tensor(loop.token_ids)[labels], torch.ones(n, dtype=torch.bool)
    return loop, make(rows), {"fixture_heldout": make(max(rows // 2, classes))}, {
        "scope": "synthetic native-readout algebra fixture, no real event capture or live physiology"}


def _captured(base, feature_path, seed):
    from tools.train_knowledge_pack import (build_core, configure_instance_synapses,
                                            load_feature_data, sha256_file)
    from ziwago.cognition.language.role_vsa import operator_sha256
    import os
    base_sha = sha256_file(base)
    data = load_feature_data(feature_path, base_sha, operator_sha256())
    core = build_core(ROOT, seed)
    core.load_self_contained_checkpoint(base, mmap=(os.name != "nt"), transactional=False,
                                        adopt_checkpoint_tensors=True)
    core.use_ngrams = False
    core.moe_cortex.use_manual_domain_bias = False
    loop = core.spiking_language_loop
    loop.router_credit_enabled = False
    if (loop.architecture_id != data["sll_architecture_id"]
            or loop.d_features != data["d_features"]):
        raise ValueError("Base SLL incompatible with captured observations")
    configure_instance_synapses(core)
    targets = data["target_ids"].reshape(-1)
    foils = data["foil_ids"].reshape(-1)
    features = data["features"].reshape(-1, loop.d_features)
    spikes = data["zonal_spike_counts"].reshape(-1)
    # Match the existing knowledge-pack experiment's predeclared vocabulary,
    # including heldout target/foil token IDs, but never train on heldout rows.
    pre_indices = [i for i, row in enumerate(data["examples"])
                   if row["split"] in {"gate1", "train16", "heldout8"}]
    loop.ensure_tokens(sorted({int(targets[i]) for i in pre_indices} | {int(foils[i]) for i in pre_indices}))
    def split(name, branch):
        idx = [i for i, row in enumerate(data["examples"])
               if row["split"] == name and row.get("branch") == branch]
        if not idx:
            raise ValueError(f"Missing required split: {name}/{branch}")
        return features[idx], targets[idx], (spikes[idx] > 0) & (features[idx].norm(dim=1) > 0)
    train = split("train16", "shift_on")
    heldout = {f"heldout8/{b}": split("heldout8", b) for b in ("shift_on", "shift_off", "role_reversed")}
    # Return only the native SLL; real training stays outside the organism. The
    # loop owns moe_cortex but the candidate copier never invokes it.
    return loop, train, heldout, {
        "scope": "verified captured SLL cache; readout algebra only, no live continuation",
        "base_checkpoint_sha256": base_sha, "feature_data_sha256": sha256_file(feature_path),
        "role_operator_sha256": operator_sha256(),
        "event_mask": "positive recorded zonal spike count and nonzero feature norm",
        "heldout_vocabulary": "IDs pre-registered per native knowledge-pack protocol; no heldout features fitted",
    }


@torch.no_grad()
def score(loop, weights, dataset):
    x, y, mask = dataset
    keep = mask.to(x.device)
    rows = x[keep].to(weights)
    out = {"positions": int(len(x)), "event_positions": int(len(rows)),
           "eventless_positions": int(len(x) - len(rows)), "correct": 0,
           "scored_positions": 0, "mean_nll": None}
    if not len(rows):
        return out
    labels = [loop.token_to_col[int(t)] for t in y[mask.to(y.device)].tolist()]
    target_cols = torch.tensor(labels, dtype=torch.long, device=weights.device)
    total_nll = 0.0
    # Bounded by approximately 2 * 32 MB logits in the scoring path.
    chunk = max(1, (32 << 20) // (max(1, weights.shape[1]) * weights.element_size()))
    for start in range(0, len(rows), chunk):
        xb = rows[start:start + chunk]
        tgt = target_cols[start:start + chunk]
        logits = loop.decoder_input(xb) @ weights
        total_nll += torch.nn.functional.cross_entropy(logits, tgt, reduction="sum").item()
        # Same first-token scoring convention as native evaluate_rows: EOS
        # excluded for top1, but NLL remains full-vocabulary objective.
        if 50256 in loop.token_to_col:
            logits[:, loop.token_to_col[50256]] = -torch.inf
        out["correct"] += int((logits.argmax(dim=1) == tgt).sum())
        out["scored_positions"] += len(tgt)
    out["mean_nll"] = total_nll / out["scored_positions"]
    return out


def cost_model(fit_seconds, *, capture_seconds=None, import_seconds=None,
               warmup_ticks=None, seconds_per_tick=None):
    """Report cost only for provided measurements; no invented tick estimate."""
    supplied = [fit_seconds, capture_seconds, import_seconds, seconds_per_tick]
    if any(v is not None and (not math.isfinite(v) or v < 0) for v in supplied):
        raise ValueError("Costs must be nonnegative and finite")
    if warmup_ticks is not None and (not isinstance(warmup_ticks, int) or warmup_ticks < 0):
        raise ValueError("Warmup ticks must be nonnegative")
    if seconds_per_tick == 0:
        raise ValueError("Seconds per tick must be positive")
    warmup_seconds = (warmup_ticks * seconds_per_tick if warmup_ticks is not None
                      and seconds_per_tick is not None else None)
    values = (fit_seconds, capture_seconds, import_seconds, warmup_seconds)
    total = sum(values) if all(v is not None for v in values) else None
    if total is not None and not math.isfinite(total):
        raise ValueError("Total cost overflow")
    return {"fit_seconds": fit_seconds, "capture_seconds": capture_seconds,
            "import_seconds": import_seconds, "warmup_ticks": warmup_ticks,
            "seconds_per_tick": seconds_per_tick, "warmup_seconds": warmup_seconds,
            "total_seconds": total,
            "fit_equivalent_tick_budget": fit_seconds / seconds_per_tick if seconds_per_tick else None,
            "warmup_vs_fit_ratio": warmup_seconds / fit_seconds if warmup_seconds is not None and fit_seconds else None,
            "complete": total is not None}


def compare(loop, train, heldout, *, epochs, batch_size, lr, external_lr=None, anchor_strength=0.,
            measured_cost=None):
    """Same frozen source, selected evidence and epochs; different update rules."""
    x, y, mask = train
    if not loop.learning_enabled or loop.mode != "normal" or not loop.projector_updates_enabled:
        raise ValueError("Baseline cached readout learning is disabled")
    # Clone only fields potentially modified by sequential readout training;
    # do not allocate/copy full cortex or dynamic state.
    sequential = copy.copy(loop)
    sequential.w_projector = loop.w_projector.detach().clone()
    sequential.last_features = loop.last_features.detach().clone().to(loop.w_projector)
    sequential.token_ids = list(loop.token_ids)
    sequential.token_to_col = dict(loop.token_to_col)
    rms = getattr(loop, "_projector_rms_state", None)
    if torch.is_tensor(rms):
        sequential._projector_rms_state = rms.detach().clone().to(loop.w_projector.device)
    sequential.learning_rate = lr
    device = loop.w_projector.device
    datasets = {"train": train, **heldout}
    before = {name: score(loop, loop.w_projector, data) for name, data in datasets.items()}
    _sync(device)
    started = time.perf_counter()
    seq_updates = 0
    # Native learn_batch iterates the actual positions in their given order.
    # Avoid its eager token registration on masked IDs by passing only verified
    # positions (comparative denominator remains original).
    sx, sy = x[mask.to(x.device)], y[mask.to(y.device)]
    for _ in range(epochs):
        receipt = sequential.learn_batch(sx.unsqueeze(0), sy.unsqueeze(0),
                                         token_ids=sequential.token_ids)
        seq_updates += receipt["updated"]
    _sync(device)
    seq_time = time.perf_counter() - started
    _sync(device)
    started = time.perf_counter()
    candidate = fit_external_readout(loop, x, y, mask, epochs=epochs,
                                    batch_size=batch_size, learning_rate=lr if external_lr is None else external_lr,
                                    anchor_strength=anchor_strength)
    _sync(device)
    batch_time = time.perf_counter() - started
    positions = int(mask.sum()) * epochs
    return {
        "scope": "cached readout fit timing; no feature capture, live inference or assimilation measured",
        "device": str(device), "dtype": str(loop.w_projector.dtype),
        "threads": torch.get_num_threads(), "width": int(loop.d_features),
        "vocab_size": len(loop.token_ids), "processed_training_event_positions": positions,
        "before": before,
        "sequential": {"optimizer": sequential.projector_optimizer, "learning_rate": lr,
                       "updates": seq_updates, "fit_seconds": seq_time,
                       "scores": {name: score(loop, sequential.w_projector, data) for name, data in datasets.items()}},
        "external": {**candidate.report, "fit_seconds": batch_time,
                     "scores": {name: score(loop, candidate.weights, data) for name, data in datasets.items()}},
        "cached_fit_speed_ratio": seq_time / batch_time if batch_time > 0 else None,
        "delta_between_rules_l2": float((candidate.weights.float() - sequential.w_projector.float()).norm()),
        "equivalent_rule_claimed": False,
        "cost": cost_model(batch_time, **(measured_cost or {})),
        "claim_limits": "Synthetic fixture is not organism performance. Real cache evaluates frozen observations only. "
                        "Different learning objective may change generalization and needs an independent live gate. "
                        "No full-system Mode A/B parity, BPTT acceleration or x reduction established.",
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-checkpoint", type=Path)
    p.add_argument("--feature-data", type=Path)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--classes", type=int, default=16)
    p.add_argument("--rows", type=int, default=128)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=.2)
    p.add_argument("--external-lr", type=float, help="Independent external mean-gradient LR (default: --lr). "
                   "Tune on training objective, never the heldout rows.")
    p.add_argument("--anchor-strength", type=float, default=0.)
    p.add_argument("--capture-seconds", type=float)
    p.add_argument("--import-seconds", type=float)
    p.add_argument("--warmup-ticks", type=int)
    p.add_argument("--seconds-per-tick", type=float)
    p.add_argument("--report", type=Path)
    args = p.parse_args(argv)
    if bool(args.base_checkpoint) != bool(args.feature_data):
        p.error("real-cache benchmark needs both --base-checkpoint and --feature-data")
    if min(args.classes, args.rows, args.epochs, args.batch_size) < 1 or args.classes < 2:
        p.error("positive rows/epochs/batch size and at least two classes required")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    if args.device == "mps" and not torch.backends.mps.is_available():
        p.error("MPS unavailable")
    if args.report is not None and args.report.exists():
        p.error("refusing to overwrite an existing report")
    if args.base_checkpoint:
        loop, train, heldout, context = _captured(args.base_checkpoint, args.feature_data, args.seed)
    else:
        loop, train, heldout, context = _synthetic(args.seed, args.classes, args.rows)
    loop.w_projector = loop.w_projector.to(args.device)
    loop.last_features = loop.last_features.to(args.device)
    report = {"input": context, **compare(loop, train, heldout, epochs=args.epochs,
            batch_size=args.batch_size, lr=args.lr, external_lr=args.external_lr, anchor_strength=args.anchor_strength,
            measured_cost={name: getattr(args, name) for name in (
                "capture_seconds", "import_seconds", "warmup_ticks", "seconds_per_tick")})}
    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as out:
            out.write(serialized + "\n")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
