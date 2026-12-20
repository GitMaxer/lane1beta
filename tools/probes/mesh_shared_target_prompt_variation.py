#!/usr/bin/env python3
"""Hold target response frequency fixed while varying prompt wording.

Three paraphrase prompts train the same response three times. The response BPE
targets and address columns match the surface-repetition control; only the
prompt surfaces differ. Measurement helpers replay held-out semantic-phase
answers from the real chat start. Run through tools/limited_run.py.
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
PROBE_DIR = str(Path(__file__).resolve().parent)
if PROBE_DIR not in sys.path:
    sys.path.insert(0, PROBE_DIR)

from mesh_contextual_v2_p3_three_arm_training import TRAIN_EXAMPLES  # noqa: E402
from mesh_semantic_phase_alignment import (  # noqa: E402
    GOLD_ANSWERS,
    PROMPT,
    _capture_chat_start,
    _target_score_deltas,
    _trace_answers,
    _train_with_credit_attribution,
)

PROMPTS = [item["prompt"] for item in TRAIN_EXAMPLES]
SHARED_RESPONSE = TRAIN_EXAMPLES[0]["response"]
EVAL_PROMPTS = {
    "familiar_surface": PROMPT,
    "heldout_formulation": "Why do camels last so long during dry periods?",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "mesh_shared_target_prompt_variation_20261127.json")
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
        raise RuntimeError("Shared-target variation probe requires a fresh organism.")
    core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw))

    response_ids = list(core.encode_text(SHARED_RESPONSE))
    pairs = []
    for prompt in PROMPTS:
        prompt_ids = list(core.encode_text(prompt))
        pairs.append(TokenizedDialogPair(
            source_dataset="camel_shared_target_prompt_variation",
            stimulus_ids=prompt_ids, response_ids=list(response_ids),
            quality_reward_hint=1.0, split="train"))

    # Equalize the address layout with the earlier fully varied arm, including
    # labels not used by this shared-target treatment.
    shared_columns = {
        int(token_id)
        for item in TRAIN_EXAMPLES
        for token_id in core.encode_text(item["response"])
    } | {int(core.eos_token_id)}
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

    report = {
        "schema": "ziwago.mesh_shared_target_prompt_variation.v1",
        "checkpoint_loaded": False,
        "seed": int(args.seed),
        "treatment": "three prompt formulations, one identical response surface per pair",
        "prompts": PROMPTS,
        "shared_response": SHARED_RESPONSE,
        "shared_response_bpe_per_pair": len(response_ids),
        "input_bpe_total": sum(len(pair.stimulus_ids) for pair in pairs),
        "target_bpe_total": sum(len(pair.response_ids) for pair in pairs),
        "shared_readout_target_columns_including_eos": len(shared_columns),
        "same_seed_comparator_reports": [
            "runs/mesh_positional_variation_controlled_20261127.json",
            "runs/mesh_semantic_phase_credit_20261127.json",
        ],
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
        "evaluation_prompts": EVAL_PROMPTS,
        "heldout_gold_answers": GOLD_ANSWERS,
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
        "input_bpe_total": report["input_bpe_total"],
        "target_bpe_total": report["target_bpe_total"],
        "training": report["training_summary"],
        "credit_by_target_class": training_credit["by_target_class"],
        "target_score_deltas": {
            key: value["by_phase"]
            for key, value in report["target_score_deltas_after_minus_before"].items()
        },
        "free_run_before": {key: value["free_run"] for key, value in baseline_starts.items()},
        "free_run_after": {key: value["free_run"] for key, value in trained_starts.items()},
        "answers_after": {
            query: {
                answer: {
                    "median_rank": value["teacher_forced"]["gold_rank_median"],
                    "top1": value["teacher_forced"]["gold_top1_hits"],
                    "top5": value["teacher_forced"]["gold_top5_hits"],
                    "phase_ranks": value["teacher_forced"]["phase_rank_medians"],
                } for answer, value in traces["answers"].items()
            } for query, traces in trained.items()
        },
        "target_score_deltas": {
            key: value["by_phase"]
            for key, value in report["target_score_deltas_after_minus_before"].items()
        },
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
