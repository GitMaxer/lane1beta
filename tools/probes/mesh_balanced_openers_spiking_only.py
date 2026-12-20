#!/usr/bin/env python3
"""Check whether the spiking training scope alone creates boundary-first output."""
from __future__ import annotations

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

from mesh_balanced_openers_probe import TRAIN_ROWS  # noqa: E402
from mesh_contextual_v2_p3_three_arm_training import TRAIN_EXAMPLES  # noqa: E402
from mesh_shared_target_prompt_variation import EVAL_PROMPTS  # noqa: E402
from mesh_semantic_phase_alignment import GOLD_ANSWERS, _capture_chat_start  # noqa: E402


def main() -> int:
    import argparse
    import torch
    from ziwago.app.data import TokenizedDialogPair
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "mesh_balanced_openers_spiking_only_20261127.json")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--max-tokens", type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(4)
    started = time.perf_counter()
    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=None, workers=1, cpu_threads=4,
        seed=args.seed, auto_load_checkpoint=False, runtime_version=20)
    core = assistant.organism
    if assistant.loaded_checkpoint_info:
        raise RuntimeError("Spiking-only scope probe requires a fresh organism.")
    core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw))

    pairs = []
    target_ids: set[int] = set()
    rows = []
    for prompt, response in TRAIN_ROWS:
        prompt_ids = list(core.encode_text(prompt))
        response_ids = list(core.encode_text(response))
        target_ids.update(int(token_id) for token_id in response_ids)
        pairs.append(TokenizedDialogPair(
            source_dataset="camel_balanced_openers_microset",
            stimulus_ids=prompt_ids, response_ids=response_ids,
            quality_reward_hint=1.0, split="train"))
        rows.append({"prompt": prompt, "response": response,
                     "prompt_bpe": len(prompt_ids), "target_bpe": len(response_ids)})

    shared_columns = {
        int(token_id)
        for item in TRAIN_EXAMPLES
        for token_id in core.encode_text(item["response"])
    } | target_ids | {int(core.eos_token_id)}
    for answer in GOLD_ANSWERS:
        shared_columns.update(int(token_id) for token_id in core.encode_text(answer))
    for token_id in sorted(shared_columns):
        core.dendritic_plateau_readout._ensure_token_col(token_id)

    candidate_ids = {
        "period": next(int(token_id) for token_id in core.encode_text(GOLD_ANSWERS[0])
                        if core.decode_token(int(token_id)).strip() == "."),
        "Camels": int(core.encode_text(GOLD_ANSWERS[0])[0]),
        "Hump": int(core.encode_text(GOLD_ANSWERS[1])[0]),
        "Fat": int(core.encode_text(GOLD_ANSWERS[2])[0]),
    }

    def snapshot(label: str):
        data = {}
        for query_name, prompt in EVAL_PROMPTS.items():
            start = _capture_chat_start(assistant, max_tokens=args.max_tokens, prompt=prompt)
            logits = start["first_logits"].detach().float()
            token_ids = list(start["first_ids"])
            top = int(logits.argmax())
            scores = {}
            for name, token_id in candidate_ids.items():
                idx = token_ids.index(token_id) if token_id in token_ids else None
                scores[name] = {
                    "rank": (int((logits > logits[idx]).sum().item()) + 1
                             if idx is not None else None),
                    "logit": float(logits[idx]) if idx is not None else None,
                }
            data[query_name] = {
                "prompt": prompt,
                "first_top1": core.decode_token(token_ids[top]),
                "candidate_scores": scores,
                "free_run": start["free_run"],
            }
        return data

    baseline = snapshot("baseline")
    before_updates = int(core.spiking_language_loop.total_updates)
    training = core.train_wave_with_neuromodulator_reward(
        pairs, wave_idx=1, training_modules=["spiking"])
    after_updates = int(core.spiking_language_loop.total_updates)
    after = snapshot("after_spiking_only")

    report = {
        "schema": "ziwago.mesh_balanced_openers_spiking_only.v1",
        "checkpoint_loaded": False,
        "seed": int(args.seed),
        "training_modules": ["spiking"],
        "training_examples": rows,
        "shared_readout_target_columns_including_eval_answers_and_eos": len(shared_columns),
        "candidate_ids": candidate_ids,
        "spiking_updates_before": before_updates,
        "spiking_updates_after": after_updates,
        "training_summary": {key: training.get(key) for key in (
            "pairs", "tokens_trained", "spiking_token_updates",
            "spiking_neural_spike_tokens", "spiking_feature_nonzero_tokens",
            "synaptic_mesh_time_resolved_credit_tokens",
            "synaptic_mesh_time_resolved_credit_ticks", "synaptic_mesh_update_norm_sum",
            "hippocampal_episode_store_attempts", "hippocampal_episodes_trained",
            "physiology_blocked_pairs", "elapsed_sec") if key in training},
        "baseline": baseline,
        "after": after,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "elapsed_seconds": report["elapsed_seconds"],
        "training_summary": report["training_summary"],
        "spiking_updates": [before_updates, after_updates],
        "first_step": {
            q: {"before": {"top1": baseline[q]["first_top1"],
                            "ranks": {k:v["rank"] for k,v in baseline[q]["candidate_scores"].items()}},
                "after": {"top1": after[q]["first_top1"],
                           "ranks": {k:v["rank"] for k,v in after[q]["candidate_scores"].items()}},
                "free_run": after[q]["free_run"]}
            for q in EVAL_PROMPTS
        },
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
