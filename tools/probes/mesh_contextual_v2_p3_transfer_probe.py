#!/usr/bin/env python3
"""Measure one-example transfer after local SLL/mesh training.

One Dolly-15k pair trains a fresh mesh-contextual-v2 organism; a distinct
nearby pair is teacher-forced before and after. This is a narrow transfer probe,
not a quality benchmark or free-run evaluation. Run via tools/limited_run.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_PATH = ROOT / "data" / "hf" / "dolly15k" / "databricks-dolly-15k.jsonl"


def _select_pairs(core, count: int = 2):
    selected = []
    with DATA_PATH.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            row = json.loads(line)
            instruction = str(row.get("instruction") or "").strip()
            context = str(row.get("context") or "").strip()
            response = str(row.get("response") or "").strip()
            prompt = instruction if not context else f"{instruction}\n{context}"
            prompt_ids = core.encode_text(prompt)
            response_ids = core.encode_text(response)
            if (20 <= len(prompt) <= 120 and 24 <= len(response) <= 180
                    and 4 <= len(prompt_ids) <= 64
                    and 2 <= len(response_ids) < core.dendritic_plateau_readout.max_pos):
                sample_hash = hashlib.sha256(
                    (prompt + "\n" + response).encode("utf-8")).hexdigest()
                selected.append({
                    "line": line_number, "row": row, "prompt": prompt,
                    "response": response, "prompt_ids": prompt_ids,
                    "response_ids": response_ids, "sha256": sample_hash,
                })
                if len(selected) >= count:
                    return selected
    raise RuntimeError(f"Found only {len(selected)} usable pairs; need {count}.")


def _likelihood_summary(value: dict[str, Any]) -> dict[str, Any]:
    keys = ("available", "reason", "token_count", "mean_nll", "nll_sum",
            "top1_accuracy", "top_k_accuracy", "candidate_misses")
    return {key: value.get(key) for key in keys if key in value}


def _mesh_likelihood(core, prompt: str, target_ids: list[int], top_k: int = 5) -> dict[str, Any]:
    """Score targets through the full mesh decoder without context-bank leakage."""
    import torch

    ablation = {"readout_core": True, "readout_swr": True,
                "readout_bank": True, "hippo_pool": True, "ba44": True}
    with core.evaluation_context():
        q_raw = core.compute_stimulus_vec64(core.encode_text(prompt))
        q_vec, _, _ = core._prepare_language_query(prompt, q_raw, use_ngrams=False)
        nll_sum = 0.0
        top1_hits = 0
        topk_hits = 0
        misses = 0
        for position, target in enumerate(target_ids):
            token_ids, logits, _, _ = core._language_token_distribution(
                q_vec, target_ids[:position], position, use_tdr=False,
                ablation=ablation)
            if int(target) not in token_ids or not logits.numel():
                misses += 1
                nll_sum += 27.6310211159
                continue
            column = token_ids.index(int(target))
            nll_sum -= float(logits.log_softmax(0)[column])
            top1_hits += int(int(logits.argmax()) == column)
            k = min(max(1, int(top_k)), int(logits.numel()))
            topk_hits += int(column in torch.topk(logits, k=k).indices.tolist())
        count = max(1, len(target_ids))
        return {
            "available": misses == 0,
            "token_count": len(target_ids),
            "mean_nll": nll_sum / count,
            "nll_sum": nll_sum,
            "top1_accuracy": top1_hits / count,
            "top_k_accuracy": topk_hits / count,
            "candidate_misses": misses,
            "evaluation_route": "full mesh decoder; readout, TDR, BA44 and hippocampus ablated",
        }


def _sample_summary(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "source": "Dolly-15k local copy",
        "line_1based": item["line"],
        "category": str(item["row"].get("category") or ""),
        "sha256": item["sha256"],
        "prompt_token_count": len(item["prompt_ids"]),
        "response_token_count": len(item["response_ids"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "mesh_contextual_v2_p3_transfer_20261126.json")
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()

    import torch
    from ziwago.app.data import TokenizedDialogPair
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    torch.set_num_threads(4)
    started = time.perf_counter()
    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=None, workers=1, cpu_threads=4,
        seed=args.seed, auto_load_checkpoint=False, runtime_version=20)
    core = assistant.organism
    if assistant.loaded_checkpoint_info:
        raise RuntimeError("P3 transfer probe must start without a checkpoint.")

    train_item, heldout_item = _select_pairs(core, count=2)
    loop = core.spiking_language_loop
    loop.ensure_tokens(sorted(core._id_to_token_raw))
    train_before = _mesh_likelihood(
        core, train_item["prompt"], train_item["response_ids"])
    heldout_before = _mesh_likelihood(
        core, heldout_item["prompt"], heldout_item["response_ids"])
    mesh = core.moe_cortex.synaptic_mesh
    projector_norm_before = float(loop.w_projector.detach().float().norm())
    encoder_before = loop.temporal_encoder.detach().clone()
    zone_before = mesh.zone_connection_weights.detach().clone()
    recurrent_before = mesh.recurrent_connection_weights.detach().clone()

    pair = TokenizedDialogPair(
        source_dataset="dolly15k_p3_transfer_probe",
        stimulus_ids=list(train_item["prompt_ids"]),
        response_ids=list(train_item["response_ids"]),
        quality_reward_hint=1.0, split="train")
    training = core.train_wave_with_neuromodulator_reward(
        [pair], wave_idx=1, training_modules=["spiking"])
    train_after = _mesh_likelihood(
        core, train_item["prompt"], train_item["response_ids"])
    heldout_after = _mesh_likelihood(
        core, heldout_item["prompt"], heldout_item["response_ids"])

    training_summary = {key: value for key, value in training.items()
                        if key not in {"organism"}}
    result = {
        "schema": "ziwago.mesh_contextual_v2_p3_transfer.v1",
        "purpose": "single-pair local training with one distinct held-out pair; isolated mesh transfer, not free-run quality",
        "checkpoint_loaded": False,
        "seed": int(args.seed),
        "source_path": str(DATA_PATH.relative_to(ROOT)),
        "train_pair": _sample_summary(train_item),
        "heldout_pair": _sample_summary(heldout_item),
        "vocabularies": {
            "mesh_decoder_tokens": len(loop.token_ids),
            "tokenizer_vocab": len(core._id_to_token_raw),
            "readout_context_columns": len(core.dendritic_plateau_readout.col_to_tok),
        },
        "train_before": _likelihood_summary(train_before),
        "heldout_before": _likelihood_summary(heldout_before),
        "training": training_summary,
        "train_after": _likelihood_summary(train_after),
        "heldout_after": _likelihood_summary(heldout_after),
        "weight_changes": {
            "sll_projector_global_norm_before": projector_norm_before,
            "sll_projector_global_norm_after": float(loop.w_projector.detach().float().norm()),
            "sll_temporal_encoder_delta_l2": float(
                (loop.temporal_encoder.detach() - encoder_before).norm()),
            "mesh_zone_connection_delta_l2": float(
                (mesh.zone_connection_weights.detach() - zone_before).norm()),
            "mesh_recurrent_connection_delta_l2": float(
                (mesh.recurrent_connection_weights.detach() - recurrent_before).norm()),
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "elapsed_seconds": result["elapsed_seconds"],
        "vocabularies": result["vocabularies"],
        "train_pair": result["train_pair"],
        "heldout_pair": result["heldout_pair"],
        "train_before": result["train_before"],
        "train_after": result["train_after"],
        "heldout_before": result["heldout_before"],
        "heldout_after": result["heldout_after"],
        "training_summary": {
            key: training_summary.get(key) for key in (
                "pairs", "tokens", "tokens_trained", "throughput_tok_per_sec",
                "elapsed_sec", "training_modules", "spiking_token_updates",
                "spiking_feature_nonzero_tokens", "spiking_neural_spike_tokens",
                "synaptic_mesh_update_norm_sum", "physiology_blocked_pairs")
        },
        "weight_changes": result["weight_changes"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
