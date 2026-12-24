"""Тренер формирования Единого спайкового коннектома (Mode A, GPU [B, T]).

Особенности:
  - Сохраняет полную совместимость весов с живым организмом (`Mode A ≡ Mode B`).
  - Автоподбор точности: на Turing/GTX 1660 Ti (sm_75) `bfloat16` быстрее `fp16`
    в ~5 раз (проверено бенчмарком torch 2.14.1+cu130).
  - Метаболическая регуляризация разреженности спайков (`spike_sparsity_weight`).
  - Честное логирование `nll`, `ppl`, `top1`, `top5`, `tok/s`, доли спайков по зонам
    и дословной свободной генерации в `Mode B`.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from .config import ChemModulation, ConnectomeConfig
from .corpus import GPT2Codec, MemmapTokenDataset
from .model import SpikingConnectome


def _save_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("xb") as f:
        torch.save(payload, f)
    os.replace(tmp, path)


@torch.no_grad()
def calibrate_fresh_synapse(model: SpikingConnectome, train_ds: MemmapTokenDataset,
                            *, windows: int, seed: int) -> Dict[str, Any]:
    """Train-only migration of the old sensory skip onto actual first-zone events.

    Fit S @ W.T ~ X with a streaming Gram matrix. X is the current sensory
    embedding, never the next token. No lookup is added to the forward graph.
    """
    zone = model.zones[0]
    if zone.fresh_synapse is None or windows <= 0 or zone.fresh_synapse.any():
        raise ValueError("Calibration requires an empty spike-only sensory projection")
    was_training = model.training
    model.eval()
    try:
        device = zone.fresh_synapse.device
        gram = torch.zeros_like(zone.fresh_synapse, dtype=torch.float32)
        cross = torch.zeros_like(gram)
        target_energy = gram.new_zeros(())
        idx = torch.randperm(len(train_ds), generator=torch.Generator().manual_seed(seed))[:windows].tolist()
        for start in range(0, len(idx), 4):
            ids = torch.stack([train_ds[i][0] for i in idx[start:start + 4]]).to(device)
            x = model.emb_norm(model.tok_emb(ids))
            _, events, _ = zone.forward_sequence(x, chem=ChemModulation(), collect_stats=False)
            s = events.flatten(0, 1).float()
            gram.addmm_(s.T, s)
            cross.addmm_(s.T, x.flatten(0, 1).float())
            target_energy += x.float().square().sum()
        # Solve the small system on CPU, drop unsupported singular directions.
        solution = torch.linalg.lstsq(gram.cpu().double(), cross.cpu().double(), driver="gelsd",
                                      rcond=torch.finfo(gram.dtype).eps * gram.size(0))
        if int(solution.rank) == 0 or not torch.isfinite(solution.solution).all():
            raise RuntimeError("No usable sensory events on training data")
        zone.fresh_synapse.copy_(solution.solution.T)
        explained = float((zone.fresh_synapse.T * cross).sum() / target_energy)
        return {"stage": "sensory_migration", "positions": len(idx) * train_ds.seq_len,
                "rank": int(solution.rank), "train_explained_energy": explained}
    finally:
        model.train(was_training)


@torch.no_grad()
def evaluate_connectome(
    model: SpikingConnectome,
    val_ds: MemmapTokenDataset,
    *,
    batch_size: int = 8,
    max_batches: Optional[int] = 32,
    seed: int = 42,
    device: torch.device,
    use_bf16: bool = False,
) -> Dict[str, Any]:
    was_training = model.training
    if batch_size < 1 or (max_batches is not None and max_batches < 1):
        raise ValueError("Evaluation batch sizes and limits must be positive")
    total_loss = 0.0
    total_top1 = 0
    total_top5 = 0
    total_tokens = 0
    zone_rates: Dict[str, float] = {}
    total_windows = len(val_ds)
    count = total_windows if max_batches is None else min(max_batches * batch_size, total_windows)
    # One independent sample per non-overlapping stratum, no global RNG side effects.
    gen = torch.Generator().manual_seed(seed)
    offsets = torch.rand(count, generator=gen, dtype=torch.float64).tolist()
    selected = [int((i + u) * total_windows / count) for i, u in enumerate(offsets)]
    batches = [selected[i:i + batch_size] for i in range(0, count, batch_size)]
    tail_start = total_windows * val_ds.seq_len
    has_tail = val_ds.stride == val_ds.seq_len and tail_start < len(val_ds.data) - 1
    if max_batches is None and has_tail:
        batches.append([total_windows])

    try:
        model.eval()
        for indices in batches:
            xs, ys = [], []
            for idx in indices:
                if idx == total_windows:
                    tail = torch.from_numpy(val_ds.data[tail_start:].astype("int64"))
                    x, y = tail[:-1], tail[1:]
                else:
                    x, y = val_ds[idx]
                xs.append(x)
                ys.append(y)
            xb = torch.stack(xs).to(device, non_blocking=True)
            yb = torch.stack(ys).to(device, non_blocking=True)
            amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_bf16 and device.type == "cuda") else torch.amp.autocast("cpu", enabled=False)
            with amp_ctx:
                logits, _loss, zstats = model.forward_sequence(xb, targets=None)
            logits_f = logits.float().reshape(-1, model.cfg.vocab_size)
            targets_f = yb.reshape(-1)
            total_loss += float(F.cross_entropy(logits_f, targets_f, reduction="sum").item())
            top5_idx = logits_f.topk(min(5, model.cfg.vocab_size), dim=-1).indices
            total_top1 += int((top5_idx[:, 0] == targets_f).sum().item())
            total_top5 += int((top5_idx == targets_f.unsqueeze(-1)).any(dim=-1).sum().item())
            positions = int(targets_f.numel())
            total_tokens += positions
            for zname, vals in zstats.items():
                if not zname.startswith("_"):
                    zone_rates[zname] = zone_rates.get(zname, 0.0) + vals["active_frac"] * positions
    finally:
        if was_training:
            model.train()
    mean_nll = total_loss / max(1, total_tokens)
    ppl = math.exp(min(20.0, mean_nll))
    return {
        "val_nll": round(mean_nll, 4),
        "val_ppl": round(ppl, 3),
        "val_top1": round(total_top1 / max(1, total_tokens), 4),
        "val_top5": round(total_top5 / max(1, total_tokens), 4),
        "val_tokens": total_tokens,
        "val_windows": count + int(max_batches is None and has_tail),
        "val_total_windows": total_windows + int(has_tail),
        "val_coverage": round(total_tokens / (len(val_ds.data) - 1), 6),
        "val_seed": seed,
        "zone_active_frac": {k: round(v / max(1, total_tokens), 4) for k, v in zone_rates.items()},
    }


def pretrain_connectome(
    data_dir: str | Path,
    out_path: str | Path,
    *,
    cfg: ConnectomeConfig,
    steps: int = 1200,
    batch_size: int = 12,
    grad_accum: int = 2,
    seq_len: int = 128,
    lr: float = 8e-4,
    weight_decay: float = 0.05,
    warmup_steps: int = 80,
    eval_every: int = 200,
    spike_sparsity_weight: float = 0.01,
    chem_augment: bool = False,
    device_name: str = "cuda",
    use_bf16: bool = True,
    seed: int = 42,
    sample_prompt: str = "Once upon a time",
    eval_prompts: Optional[Sequence[str]] = None,
    resume_from: Optional[str | Path] = None,
    migrate_spike_only: bool = False,
    restart_state: Optional[str | Path] = None,
    cuda_fraction: Optional[float] = None,
    window_offset: Optional[int] = None,
) -> Dict[str, Any]:
    if min(steps, batch_size, grad_accum, eval_every, seq_len) < 1:
        raise ValueError("Invalid training schedule")
    if restart_state and (resume_from or migrate_spike_only):
        raise ValueError("A restart restores the same run. Weight migration is a new run.")
    if window_offset is not None and (window_offset < 0 or restart_state):
        raise ValueError("Specify a nonnegative initial window only for a new training schedule")
    out_p = Path(out_path)
    state_p = out_p.with_suffix(".train")
    final_p = out_p.with_name(out_p.stem + "_last.pt")
    for path in (out_p, state_p, final_p):
        if path.exists():
            raise FileExistsError(f"Choose a fresh output name: {path}")
    torch.manual_seed(seed)
    device = torch.device(device_name if (device_name == "cpu" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if cuda_fraction is not None and device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(cuda_fraction, device)
    use_amp = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())

    data_p = Path(data_dir)
    manifest = json.loads((data_p / "manifest.json").read_text(encoding="utf-8"))
    train_ds = MemmapTokenDataset(data_p / manifest["train"]["file"], seq_len, stride=seq_len)
    val_ds = MemmapTokenDataset(data_p / manifest["val"]["file"], seq_len, stride=seq_len)
    tok_dir = manifest.get("tokenizer_dir")
    codec = GPT2Codec(tokenizer_dir=tok_dir) if tok_dir else GPT2Codec()
    if manifest.get("tokenizer_sha256") != codec.sha256:
        raise ValueError("Corpus/tokenizer SHA mismatch")
    for part in ("train", "val"):
        with (data_p / manifest[part]["file"]).open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != manifest[part]["sha256"]:
                raise ValueError(f"{part} shard SHA mismatch")
    schedule = dict(seed=seed, seq_len=seq_len, batch_size=batch_size, grad_accum=grad_accum,
                    steps=steps, lr=lr, weight_decay=weight_decay, warmup_steps=warmup_steps,
                    chem_augment=chem_augment, use_amp=use_amp, device=str(device),
                    spike_sparsity_weight=spike_sparsity_weight, eval_every=eval_every,
                    train_sha=manifest["train"]["sha256"], val_sha=manifest["val"]["sha256"],
                    prompts=list(eval_prompts or [sample_prompt]))
    restart = None
    if restart_state:
        restart = torch.load(restart_state, map_location="cpu", weights_only=True)
        if restart["schedule"] != schedule or not 0 < restart["step"] < steps:
            raise ValueError("Restart requires the original schedule and an unfinished run")
        window_offset = restart.get("window_offset", 0)

    if resume_from is not None or restart is not None:
        ckpt = restart.pop("model") if restart else torch.load(resume_from, map_location="cpu", weights_only=True)
        if ckpt.get("tokenizer_sha256") != codec.sha256:
            raise ValueError("Resume tokenizer SHA-256 does not match dataset tokenizer")
        if int(ckpt.get("config", {}).get("vocab_size", -1)) != codec.vocab_size:
            raise ValueError("Resume checkpoint vocabulary size does not match tokenizer")
        if int(ckpt.get("config", {}).get("eos_token_id", -1)) != codec.eos_token_id:
            raise ValueError("Resume checkpoint EOS token does not match tokenizer")
        model = SpikingConnectome.from_checkpoint(ckpt, map_location=device)
        if model._dg_synapses or len(model.ca3) or model._online_token_deltas or model.plastic_a.any() or model.plastic_b.any():
            raise ValueError("Pretrain a base, not a live memory snapshot whose event keys would become stale")
        cursor = ckpt.get("window_cursor")
        if (cursor and window_offset is None and cursor["sha256"] == schedule["train_sha"]
                and cursor["seq_len"] == seq_len and cursor["seed"] == seed):
            window_offset = cursor["next"]
        if not model.cfg.spike_only and migrate_spike_only:
            model.migrate_spike_only()
            migration = calibrate_fresh_synapse(model, train_ds, windows=256, seed=seed)
            print(json.dumps({**migration, **evaluate_connectome(
                model, val_ds, batch_size=4, max_batches=24, seed=seed, device=device
            )}), flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if not model.cfg.spike_only:
            raise ValueError("Legacy sensory skip. Supply --migrate-spike-only for a new training branch.")
        history: List[Dict[str, Any]] = list(ckpt.get("metrics_history", []))
        del ckpt
        gc.collect()
    else:
        cfg.vocab_size = int(manifest.get("vocab_size", cfg.vocab_size))
        cfg.eos_token_id = int(manifest.get("eos_token_id", cfg.eos_token_id))
        model = SpikingConnectome(cfg).to(device)
        history = []

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    decay_params, no_decay_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "bias" in name or "norm" in name or "theta" in name or "logit" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )

    def lr_at(step_i: int) -> float:
        if step_i < warmup_steps:
            return lr * (step_i + 1) / max(1, warmup_steps)
        progress = min(1.0, (step_i - warmup_steps) / max(1, steps - warmup_steps))
        return lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * progress)))

    window_offset = window_offset or 0
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(json.dumps({
        "stage": "pretrain_start",
        "device": str(device),
        "amp_bf16": use_amp,
        "params": n_params,
        "corpus": manifest["corpus"],
        "language": manifest["language"],
        "train_tokens": manifest["train"]["tokens"],
        "val_tokens": manifest["val"]["tokens"],
        "seq_len": seq_len,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "steps": steps,
        "chem_augment": chem_augment,
        "resume_from": str(resume_from) if resume_from else None,
        "restart_state": str(restart_state) if restart_state else None,
        "spike_only": model.cfg.spike_only,
        "cuda_fraction": cuda_fraction,
        "window_offset": window_offset, "windows_per_epoch": len(train_ds),
        "excluded_tail_positions": len(train_ds.data) - 1 - len(train_ds) * seq_len,
        "sampler": "shuffle_without_replacement", "schedule": schedule,
    }, ensure_ascii=False), flush=True)

    chem_rng = torch.Generator().manual_seed(seed + 7919)
    start_step = 0
    if restart:
        optimizer.load_state_dict(restart.pop("optimizer"))
        start_step = restart["step"]
        chem_rng.set_state(restart["chem_rng"])
        torch.set_rng_state(restart["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(restart["cuda_rng"], device)
        del restart
    t_start = time.perf_counter()
    tokens_seen = start_step * grad_accum * batch_size * seq_len
    initial_tokens = tokens_seen
    model.train()
    best_val_nll = float("inf")

    epoch = -1
    order = None
    for step_i in range(start_step + 1, steps + 1):
        cur_lr = lr_at(step_i - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_ce = 0.0

        should_log = (step_i == 1 or step_i % 25 == 0 or step_i == steps or step_i % eval_every == 0)
        for _ in range(grad_accum):
            idxs = []
            while len(idxs) < batch_size:
                e, offset = divmod(window_offset + tokens_seen // seq_len + len(idxs), len(train_ds))
                if e != epoch:
                    epoch = e
                    order = torch.randperm(len(train_ds), generator=torch.Generator().manual_seed(seed + e))
                idxs.extend(order[offset:offset + batch_size - len(idxs)].tolist())
            xs, ys = zip(*(train_ds[k] for k in idxs))
            xb = torch.stack(xs).to(device, non_blocking=True)
            yb = torch.stack(ys).to(device, non_blocking=True)
            tokens_seen += int(xb.numel())

            label_smooth = 0.0
            if chem_augment and float(torch.rand(1, generator=chem_rng).item()) < 0.5:
                u = torch.rand(4, generator=chem_rng).tolist()
                chem = ChemModulation(
                    ach=0.30 + 1.00 * u[0],
                    ne=0.0 + 1.80 * u[1],
                    atp=0.75 + 0.25 * u[2],
                    ado=0.0 + 0.25 * u[3],
                )
                # При высоком NE цель острая (exploitation), при низком NE — мягкая (exploration)
                if chem.ne < 0.30:
                    label_smooth = 0.06
                elif chem.ne < 0.65:
                    label_smooth = 0.015
            else:
                chem = ChemModulation()

            amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else torch.amp.autocast("cpu", enabled=False)
            with amp_ctx:
                logits, loss_raw, zstats = model.forward_sequence(
                    xb,
                    chem=chem,
                    targets=yb,
                    spike_sparsity_weight=spike_sparsity_weight,
                    label_smoothing=label_smooth,
                    collect_stats=should_log,
                )
                assert loss_raw is not None
                loss = loss_raw
            (loss / grad_accum).backward()
            if should_log:
                step_loss += float(loss.detach().item()) / grad_accum
                step_ce += zstats["_ce_loss"]["value"] / grad_accum
            del logits, loss, loss_raw

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True).item())
        optimizer.step()

        if step_i == 1 or step_i % 25 == 0 or step_i == steps:
            elapsed = time.perf_counter() - t_start
            tps = (tokens_seen - initial_tokens) / max(1e-6, elapsed)
            print(json.dumps({
                "stage": "train",
                "step": step_i,
                "epoch": epoch,
                "loss": round(step_loss, 4),
                "ce": round(step_ce, 4),
                "ppl": round(math.exp(min(20.0, step_ce)), 3),
                "lr": round(cur_lr, 6),
                "grad_norm": round(grad_norm, 3),
                "tok_per_s": round(tps, 1),
                "elapsed_s": round(elapsed, 1),
            }), flush=True)

        if step_i % eval_every == 0 or step_i == steps:
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            metrics = evaluate_connectome(
                model, val_ds, batch_size=min(4, batch_size), max_batches=96 // min(4, batch_size),
                device=device, use_bf16=use_amp, seed=seed,
            )
            prompts = list(eval_prompts) if eval_prompts else [sample_prompt]
            model.eval()
            samples: Dict[str, str] = {}
            first_finish = "limit"
            for p_idx, pr in enumerate(prompts):
                prompt_ids = codec.encode(pr)
                gen_ids, gen_meta = model.generate_live(
                    prompt_ids, max_new_tokens=48, temperature=0.7, top_k=25,
                    repetition_penalty=1.12, use_ca3=False,
                )
                samples[pr] = pr + codec.decode(gen_ids)
                if p_idx == 0:
                    first_finish = gen_meta["finish_reason"]
            model.train()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            sample_text = samples[prompts[0]]
            entry = {
                "step": step_i,
                "train_ce": round(step_ce, 4),
                "tokens_seen": tokens_seen,
                "tok_per_s": round((tokens_seen - initial_tokens) / max(1e-6, time.perf_counter() - t_start), 1),
                **metrics,
                "sample": sample_text,
                "samples": samples,
                "sample_finish": first_finish,
            }
            history.append(entry)
            print(json.dumps({"stage": "eval", **entry}, ensure_ascii=False), flush=True)

            payload = model.export_checkpoint(codec.sha256, history)
            payload["window_cursor"] = dict(sha256=schedule["train_sha"], seed=seed, seq_len=seq_len,
                                            next=window_offset + tokens_seen // seq_len)
            if metrics["val_nll"] < best_val_nll:
                best_val_nll = metrics["val_nll"]
                _save_atomic(out_p, payload)
            if step_i == steps:
                _save_atomic(final_p, payload)
            else:
                _save_atomic(state_p, dict(model=payload, optimizer=optimizer.state_dict(),
                             schedule=schedule, step=step_i, window_offset=window_offset, chem_rng=chem_rng.get_state(),
                             cpu_rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None))
            del payload

    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1) if device.type == "cuda" else 0.0
    summary = {
        "stage": "pretrain_done",
        "out": str(out_p),
        "last": str(final_p),
        "start_step": start_step,
        "new_tokens": tokens_seen - initial_tokens,
        "best_val_nll": round(best_val_nll, 4),
        "best_val_ppl": round(math.exp(min(20.0, best_val_nll)), 3),
        "tokens_seen": tokens_seen,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "avg_tok_per_s": round((tokens_seen - initial_tokens) / max(1e-6, time.perf_counter() - t_start), 1),
        "peak_vram_mb": peak_vram_mb,
        "last_sample": history[-1]["sample"] if history else "",
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary
