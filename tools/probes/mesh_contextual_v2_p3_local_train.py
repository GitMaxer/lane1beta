#!/usr/bin/env python3
"""Run one bounded, fresh-state SLL/mesh learning trace on one local dialog.

This measures local plasticity and same-example teacher-forced change only. It
does not measure generalization or useful free-run generation. Run on Windows
through tools/limited_run.py with a hard RAM/CPU cap.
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


def _select_pair(core):
    for line_number, line in enumerate(DATA_PATH.open("r", encoding="utf-8"), start=1):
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
            return line_number, row, prompt, response, prompt_ids, response_ids, sample_hash
    raise RuntimeError("No short, usable Dolly example found under the P3 limits.")


def _likelihood_summary(value: dict[str, Any]) -> dict[str, Any]:
    keys = ("available", "reason", "token_count", "mean_nll", "nll_sum",
            "top1_accuracy", "top_k_accuracy", "candidate_misses")
    return {key: value.get(key) for key in keys if key in value}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "mesh_contextual_v2_p3_local_train_20261126.json")
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()

    import torch

    from ziwago.app.data import TokenizedDialogPair
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    torch.set_num_threads(4)
    started = time.perf_counter()
    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=None, workers=1, cpu_threads=4,
        seed=args.seed, auto_load_checkpoint=False, runtime_version=20,
    )
    core = assistant.organism
    if assistant.loaded_checkpoint_info:
        raise RuntimeError("P3 local learning probe must start without a checkpoint.")

    line_number, row, prompt, response, prompt_ids, response_ids, sample_hash = _select_pair(core)
    loop = core.spiking_language_loop
    loop.ensure_tokens(sorted(core._id_to_token_raw))
    for token_id in [*response_ids, core.eos_token_id]:
        core.dendritic_plateau_readout._ensure_token_col(token_id)

    if len(loop.token_ids) != len(core._id_to_token_raw):
        raise RuntimeError(
            "Mesh decoder vocabulary did not initialize to the tokenizer vocabulary: "
            f"{len(loop.token_ids)} != {len(core._id_to_token_raw)}")

    before_likelihood = core.teacher_forced_likelihood(
        prompt, response, use_tdr=False, top_k=5)
    target_columns = [loop.token_to_col[int(token)] for token in [*response_ids, core.eos_token_id]]
    projector_before = loop.w_projector[:, target_columns].detach().clone()
    projector_norm_before = float(loop.w_projector.detach().float().norm())
    encoder_before = loop.temporal_encoder.detach().clone()
    mesh = core.moe_cortex.synaptic_mesh
    zone_weights_before = mesh.zone_connection_weights.detach().clone()
    recurrent_weights_before = mesh.recurrent_connection_weights.detach().clone()
    update_count_before = int(loop.total_updates)

    pair = TokenizedDialogPair(
        source_dataset="dolly15k_p3_local_probe",
        stimulus_ids=list(prompt_ids), response_ids=list(response_ids),
        quality_reward_hint=1.0, split="train")
    training = core.train_wave_with_neuromodulator_reward(
        [pair], wave_idx=1, training_modules=["spiking"])

    after_likelihood = core.teacher_forced_likelihood(
        prompt, response, use_tdr=False, top_k=5)
    projector_after = loop.w_projector[:, target_columns].detach()
    report = {
        "schema": "ziwago.mesh_contextual_v2_p3_local_train.v1",
        "purpose": "single-example local plasticity trace; not generalization or free-run quality",
        "checkpoint_loaded": False,
        "seed": int(args.seed),
        "source": {
            "dataset": "Dolly-15k local copy",
            "path": str(DATA_PATH.relative_to(ROOT)),
            "line_1based": int(line_number),
            "category": str(row.get("category") or ""),
            "sample_sha256": sample_hash,
            "prompt_token_count": len(prompt_ids),
            "response_token_count": len(response_ids),
        },
        "vocabularies": {
            "mesh_decoder_tokenizer_count": len(loop.token_ids),
            "tokenizer_vocab_count": len(core._id_to_token_raw),
            "readout_context_columns": len(core.dendritic_plateau_readout.col_to_tok),
            "mesh_training_scope": "full mesh decoder vocabulary",
        },
        "before": _likelihood_summary(before_likelihood),
        "training": training,
        "after": _likelihood_summary(after_likelihood),
        "weight_changes": {
            "sll_projector_global_norm_before": projector_norm_before,
            "sll_projector_target_columns_delta_l2": float(
                (projector_after - projector_before).norm()),
            "sll_temporal_encoder_delta_l2": float(
                (loop.temporal_encoder.detach() - encoder_before).norm()),
            "mesh_zone_connection_weights_delta_l2": float(
                (mesh.zone_connection_weights.detach() - zone_weights_before).norm()),
            "mesh_recurrent_connection_weights_delta_l2": float(
                (mesh.recurrent_connection_weights.detach() - recurrent_weights_before).norm()),
            "sll_update_count_delta": int(loop.total_updates - update_count_before),
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "elapsed_seconds": report["elapsed_seconds"],
        "vocabularies": report["vocabularies"],
        "before": report["before"],
        "training_summary": {
            key: training.get(key) for key in (
                "training_modules", "pairs", "tokens", "tokens_trained",
                "throughput_tok_per_sec", "elapsed_sec", "spiking_token_updates",
                "spiking_feature_nonzero_tokens", "spiking_neural_spike_tokens",
                "spiking_readout_update_norm_sum",
                "spiking_temporal_encoder_update_norm_sum",
                "synaptic_mesh_update_norm_sum", "physiology_blocked_pairs",
                "mean_plasticity_gate_f_mod", "mean_dopamine_DA")
        },
        "after": report["after"],
        "weight_changes": report["weight_changes"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
