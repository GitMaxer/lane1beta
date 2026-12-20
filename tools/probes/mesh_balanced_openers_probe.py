#!/usr/bin/env python3
"""Test whether repeated answer-opening BPEs help beyond one memorized opener.

Train six short paraphrases with two examples for each of three distinct
initial surfaces (Camels, Hump, Fat). Every answer has two sentence-boundary
targets. Evaluate the same three held-out answer surfaces from ordinary chat
starts. Diagnostic only; use tools/limited_run.py.
"""
from __future__ import annotations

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

TRAIN_ROWS = [
    ("Why can camels survive for long without water?",
     "Camels use hump fat for energy. They conserve water."),
    ("How do camels endure long dry periods?",
     "Hump fat gives camels energy. Their bodies conserve water."),
    ("What helps camels go for a long time between water sources?",
     "Fat in camel humps stores energy. Camels conserve water."),
    ("Why can camels travel far across deserts?",
     "Camels draw energy from hump fat. They preserve water."),
    ("How do camels conserve water in hot regions?",
     "Hump fat fuels camels for energy. Their bodies save water."),
    ("What gives camels energy during long dry trips?",
     "Fat reserves give camels energy. Their bodies conserve water."),
]


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "runs" / "mesh_balanced_openers_20261127.json")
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
        raise RuntimeError("Balanced-opener probe requires a fresh organism.")
    core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw))

    pairs = []
    target_ids: set[int] = set()
    training_rows = []
    punctuation_counts = []
    opening_counts: collections.Counter[int] = collections.Counter()
    opening_surfaces: dict[int, set[str]] = collections.defaultdict(set)
    for prompt, response in TRAIN_ROWS:
        prompt_ids = list(core.encode_text(prompt))
        response_ids = list(core.encode_text(response))
        if not prompt_ids or len(response_ids) < 2:
            raise RuntimeError("Invalid prompt/response encoding.")
        first_id = int(response_ids[0])
        opening_counts[first_id] += 1
        opening_surfaces[first_id].add(response.split(maxsplit=1)[0])
        target_ids.update(int(token_id) for token_id in response_ids)
        punctuation_counts.append(sum(
            core.decode_token(int(token_id)).strip().endswith((".", "!", "?"))
            for token_id in response_ids))
        pairs.append(TokenizedDialogPair(
            source_dataset="camel_balanced_openers_microset",
            stimulus_ids=prompt_ids, response_ids=response_ids,
            quality_reward_hint=1.0, split="train"))
        training_rows.append({
            "prompt": prompt,
            "response": response,
            "opening_word": response.split(maxsplit=1)[0],
            "opening_bpe_id": first_id,
            "opening_bpe_surface": core.decode_token(first_id),
            "prompt_bpe": len(prompt_ids),
            "target_bpe": len(response_ids),
        })

    if punctuation_counts != [2] * len(TRAIN_ROWS):
        raise RuntimeError(f"Expected two boundaries per answer, got {punctuation_counts}")
    if len(opening_counts) != 3 or sorted(opening_counts.values()) != [2, 2, 2]:
        raise RuntimeError(f"Opening BPEs are not balanced: {opening_counts}")

    shared_columns = {
        int(token_id)
        for item in TRAIN_EXAMPLES
        for token_id in core.encode_text(item["response"])
    } | target_ids | {int(core.eos_token_id)}
    for answer in GOLD_ANSWERS:
        shared_columns.update(int(token_id) for token_id in core.encode_text(answer))
    for token_id in sorted(shared_columns):
        core.dendritic_plateau_readout._ensure_token_col(token_id)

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

    opening_balance = []
    for token_id, count in sorted(opening_counts.items()):
        opening_balance.append({
            "token_id": token_id,
            "token_surface": core.decode_token(token_id),
            "example_opening_words": sorted(opening_surfaces[token_id]),
            "appearances": count,
        })
    first_target_ranks = {
        query: {
            answer: {
                "before": int(baseline[query]["answers"][answer]["teacher_forced"]["rows"][0]["gold_rank"]),
                "after": int(trained[query]["answers"][answer]["teacher_forced"]["rows"][0]["gold_rank"]),
            }
            for answer in trained[query]["answers"]
        }
        for query in EVAL_PROMPTS
    }
    report = {
        "schema": "ziwago.mesh_balanced_openers.v1",
        "checkpoint_loaded": False,
        "seed": int(args.seed),
        "training_examples": training_rows,
        "training_input_bpe_total": sum(row["prompt_bpe"] for row in training_rows),
        "training_target_bpe_total": sum(row["target_bpe"] for row in training_rows),
        "punctuation_targets_per_answer": punctuation_counts,
        "balanced_opening_bpes": opening_balance,
        "shared_readout_target_columns_including_eval_answers_and_eos": len(shared_columns),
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
        "first_target_ranks": first_target_ranks,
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
        "opening_bpes": opening_balance,
        "training": report["training_summary"],
        "credit_by_class": training_credit["by_target_class"],
        "first_target_ranks": first_target_ranks,
        "free_run_after": report["trained_chat"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
