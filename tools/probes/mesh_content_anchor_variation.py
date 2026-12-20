#!/usr/bin/env python3
"""Repeat key content anchors across different answer surfaces.

Train three prompt/answer paraphrases. Each response has the same semantic
order and two-sentence boundary pattern, while the key content BPEs recur in
all three answers. Evaluate familiar and held-out prompts with the same three
held-out gold responses from the production chat start. Diagnostic only; run
through tools/limited_run.py.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PROBE_DIR = str(Path(__file__).resolve().parent)
if PROBE_DIR not in sys.path:
    sys.path.insert(0, PROBE_DIR)

from mesh_contextual_v2_p3_three_arm_training import TRAIN_EXAMPLES  # noqa: E402
from mesh_shared_target_prompt_variation import EVAL_PROMPTS  # noqa: E402
from mesh_semantic_phase_alignment import (  # noqa: E402
    GOLD_ANSWERS,
    _capture_chat_start,
    _target_score_deltas,
    _trace_answers,
    _train_with_credit_attribution,
)

TRAIN_ANSWERS = [
    "Camels use fat in their humps as an energy reserve. Their bodies conserve water efficiently.",
    "Camels draw energy from fat stored in their humps. Their bodies save water during dry periods.",
    "Camels rely on fat in their humps for energy. Their bodies lose little water in dry conditions.",
]
TRAIN_PROMPTS = [item["prompt"] for item in TRAIN_EXAMPLES]
ANCHOR_STRINGS = {
    "initial_camels": "Camels",
    "fat": " fat",
    "hump_plural": " humps",
    "energy": " energy",
    "water": " water",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "mesh_content_anchor_variation_20261127.json")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--max-tokens", type=int, default=8)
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
        raise RuntimeError("Content-anchor variation probe requires a fresh organism.")
    core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw))

    pairs = []
    target_ids = set()
    training_rows = []
    punctuation_counts = []
    for index, (prompt, response) in enumerate(zip(TRAIN_PROMPTS, TRAIN_ANSWERS)):
        prompt_ids = list(core.encode_text(prompt))
        response_ids = list(core.encode_text(response))
        if not prompt_ids or len(response_ids) < 2:
            raise RuntimeError(f"Invalid train example {index + 1}")
        target_ids.update(response_ids)
        punctuation_counts.append(sum(
            core.decode_token(int(token_id)).strip().endswith((".", "!", "?"))
            for token_id in response_ids))
        pairs.append(TokenizedDialogPair(
            source_dataset="camel_content_anchor_paraphrase_microset",
            stimulus_ids=prompt_ids, response_ids=response_ids,
            quality_reward_hint=1.0, split="train"))
        training_rows.append({
            "prompt": prompt,
            "response": response,
            "prompt_bpe": len(prompt_ids),
            "target_bpe": len(response_ids),
        })
    if punctuation_counts != [2, 2, 2]:
        raise RuntimeError(f"Expected two sentence boundaries per answer, got {punctuation_counts}")

    # Preserve baseline comparability by initializing the previous microset's
    # target columns plus the new anchor-variant labels in every run.
    shared_columns = {
        int(token_id)
        for item in TRAIN_EXAMPLES
        for token_id in core.encode_text(item["response"])
    } | target_ids | {int(core.eos_token_id)}
    for token_id in sorted(shared_columns):
        core.dendritic_plateau_readout._ensure_token_col(token_id)

    token_frequency = collections.Counter(
        int(token_id) for pair in pairs for token_id in pair.response_ids)
    anchor_coverage = {}
    for name, surface in ANCHOR_STRINGS.items():
        ids = list(core.encode_text(surface))
        anchor_coverage[name] = {
            "surface": surface,
            "token_ids": ids,
            "token_surfaces": [core.decode_token(int(token_id)) for token_id in ids],
            "appearances": [token_frequency.get(int(token_id), 0) for token_id in ids],
        }

    baseline_starts = {
        key: _capture_chat_start(assistant, max_tokens=args.max_tokens, prompt=prompt)
        for key, prompt in EVAL_PROMPTS.items()
    }
    baseline = {key: _trace_answers(assistant, start)
                for key, start in baseline_starts.items()}
    training, training_credit = _train_with_credit_attribution(core, pairs)
    trained_starts = {
        key: _capture_chat_start(assistant, max_tokens=args.max_tokens, prompt=prompt)
        for key, prompt in EVAL_PROMPTS.items()
    }
    trained = {key: _trace_answers(assistant, start)
               for key, start in trained_starts.items()}

    report = {
        "schema": "ziwago.mesh_content_anchor_variation.v1",
        "checkpoint_loaded": False,
        "seed": int(args.seed),
        "training_examples": training_rows,
        "training_input_bpe_total": sum(row["prompt_bpe"] for row in training_rows),
        "training_target_bpe_total": sum(row["target_bpe"] for row in training_rows),
        "punctuation_targets_per_answer": punctuation_counts,
        "key_content_anchor_coverage": anchor_coverage,
        "shared_readout_target_columns_including_eos": len(shared_columns),
        "evaluation_prompts": EVAL_PROMPTS,
        "heldout_gold_answers": GOLD_ANSWERS,
        "training_modules": ["spiking", "dendritic", "hippocampus"],
        "training_summary": {key: training.get(key) for key in (
            "pairs", "tokens_trained", "spiking_token_updates",
            "spiking_neural_spike_tokens", "spiking_feature_nonzero_tokens",
            "synaptic_mesh_time_resolved_credit_tokens",
            "synaptic_mesh_time_resolved_credit_ticks", "synaptic_mesh_update_norm_sum",
            "hippocampal_episode_store_attempts", "hippocampal_episodes_trained",
            "physiology_blocked_pairs", "elapsed_sec", "throughput_tok_per_sec")
            if key in training},
        "training_credit_attribution": training_credit,
        "baseline_chat": {key: value["free_run"] for key, value in baseline_starts.items()},
        "trained_chat": {key: value["free_run"] for key, value in trained_starts.items()},
        "baseline": baseline,
        "after_training": trained,
        "target_score_deltas_after_minus_before": {
            key: _target_score_deltas(baseline[key], trained[key]) for key in EVAL_PROMPTS
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "elapsed_seconds": report["elapsed_seconds"],
        "training_input_bpe": report["training_input_bpe_total"],
        "training_target_bpe": report["training_target_bpe_total"],
        "anchor_coverage": anchor_coverage,
        "training": report["training_summary"],
        "credit_by_class": training_credit["by_target_class"],
        "free_run_after": report["trained_chat"],
        "after_first_ranks": {
            query: {answer: trace["teacher_forced"]["rows"][0]["gold_rank"]
                    for answer, trace in result["answers"].items()}
            for query, result in trained.items()
        },
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
