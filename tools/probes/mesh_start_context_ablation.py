#!/usr/bin/env python3
"""Ablate mesh input contexts from one frozen, ordinary-chat start state.

Trains the balanced-opener microset, captures the first production chat state,
then replays that same query/state/RNG under context ablations. The mesh
decoder and learned weights remain the same in every condition.
"""
from __future__ import annotations

import json
import random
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
from mesh_semantic_phase_alignment import GOLD_ANSWERS  # noqa: E402


ABLATIONS = {
    "full": {"use_tdr": True, "ablation": {}},
    "no_tdr": {"use_tdr": False, "ablation": {}},
    "no_readout": {"use_tdr": True, "ablation": {
        "readout_core": True, "readout_swr": True, "readout_bank": True}},
    "no_hippo_pool": {"use_tdr": True, "ablation": {"hippo_pool": True}},
    "no_ca3": {"use_tdr": True, "ablation": {"ca3": True}},
    "no_ba44": {"use_tdr": True, "ablation": {"ba44": True}},
    "no_chemistry": {"use_tdr": True, "ablation": {"chemistry": True}},
    "mesh_only": {"use_tdr": False, "ablation": {
        "readout_core": True, "readout_swr": True, "readout_bank": True,
        "hippo_pool": True, "ca3": True, "ba44": True, "chemistry": True}},
}


def _rng_state(torch, np, *, include_cuda: bool = False):
    return {
        "torch": torch.random.get_rng_state().clone(),
        # Calling get_rng_state_all() initializes CUDA on CPU-only organisms.
        # Preserve device RNG only when the mesh itself is placed on CUDA.
        "cuda": torch.cuda.get_rng_state_all() if include_cuda else None,
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }


def _restore_rng(torch, np, state):
    torch.random.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


def _capture_production_start(assistant, prompt: str, max_tokens: int):
    import torch

    core = assistant.organism
    captured = {"query": None, "state": None, "rng": None, "first_ids": None,
                "first_logits": None, "first_dwell": None, "first_features": None}
    original = core._language_token_distribution

    def capture(q_vec, prefix, position, *args, **kwargs):
        if captured["state"] is None:
            captured["query"] = q_vec.detach().clone()
            captured["state"] = core.export_language_dynamic_state(
                include_synapse_matrices=False)
            captured["rng"] = _rng_state(
                torch, np,
                include_cuda=core.spiking_language_loop.w_projector.device.type == "cuda")
        output = original(q_vec, prefix, position, *args, **kwargs)
        if captured["first_logits"] is None:
            captured["first_ids"] = list(output[0])
            captured["first_logits"] = output[1].detach().float().cpu().clone()
            captured["first_dwell"] = dict(getattr(output[2], "dwell_telemetry", {}) or {})
            captured["first_features"] = (
                core.spiking_language_loop.last_features.detach().float().cpu().clone())
        return output

    import numpy as np
    had_instance = "_language_token_distribution" in vars(core)
    prior_instance = vars(core).get("_language_token_distribution")
    with assistant.evaluation_context():
        core._language_token_distribution = capture
        try:
            chat = assistant.chat(prompt, max_tokens=max_tokens)
        finally:
            if had_instance:
                core._language_token_distribution = prior_instance
            else:
                delattr(core, "_language_token_distribution")
    if captured["state"] is None:
        raise RuntimeError("Ordinary chat did not reach the mesh decoder.")
    captured["free_run"] = {
        "text": str(chat.get("pure_weight_generated_response", "")),
        "finish_reason": chat.get("generation_finish_reason"),
        "generated_tokens": int(chat.get("generated_tokens_count", 0)),
        "token_winners": [
            core.decode_token(int(row["winner"]))
            for row in chat.get("token_evidence_trace", [])
            if isinstance(row, dict) and row.get("winner") is not None
        ],
    }
    captured["chat_first_winner"] = (
        core.decode_token(int(captured["first_ids"][int(captured["first_logits"].argmax())]))
        if captured["first_ids"] else None)
    return captured


def _rank(logits, token_ids, target_id: int) -> int | None:
    try:
        index = token_ids.index(int(target_id))
    except ValueError:
        return None
    return int((logits > logits[index]).sum().item()) + 1


def main() -> int:
    import argparse
    import numpy as np
    import torch
    from ziwago.app.data import TokenizedDialogPair
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "mesh_start_context_ablation_20261127.json")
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
        raise RuntimeError("Start-context ablation requires a fresh organism.")
    core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw))

    pairs = []
    target_ids: set[int] = set()
    train_rows = []
    for prompt, response in TRAIN_ROWS:
        prompt_ids = list(core.encode_text(prompt))
        response_ids = list(core.encode_text(response))
        target_ids.update(int(token_id) for token_id in response_ids)
        pairs.append(TokenizedDialogPair(
            source_dataset="camel_balanced_openers_microset",
            stimulus_ids=prompt_ids, response_ids=response_ids,
            quality_reward_hint=1.0, split="train"))
        train_rows.append({"prompt": prompt, "response": response,
                           "prompt_bpe": len(prompt_ids),
                           "target_bpe": len(response_ids)})

    shared_columns = {
        int(token_id)
        for item in TRAIN_EXAMPLES
        for token_id in core.encode_text(item["response"])
    } | target_ids | {int(core.eos_token_id)}
    for answer in GOLD_ANSWERS:
        shared_columns.update(int(token_id) for token_id in core.encode_text(answer))
    for token_id in sorted(shared_columns):
        core.dendritic_plateau_readout._ensure_token_col(token_id)

    training = core.train_wave_with_neuromodulator_reward(
        pairs, wave_idx=1, training_modules=["spiking", "dendritic", "hippocampus"])

    period_tokens = [int(token_id) for token_id in core.encode_text(GOLD_ANSWERS[0])
                     if core.decode_token(int(token_id)).strip() == "."]
    if not period_tokens:
        raise RuntimeError("Could not resolve the gold sentence-period BPE.")
    candidate_ids = {
        "period": period_tokens[0],
        "Camels": int(core.encode_text(GOLD_ANSWERS[0])[0]),
        "Hump": int(core.encode_text(GOLD_ANSWERS[1])[0]),
        "Fat": int(core.encode_text(GOLD_ANSWERS[2])[0]),
    }
    report = {
        "schema": "ziwago.mesh_start_context_ablation.v1",
        "checkpoint_loaded": False,
        "seed": int(args.seed),
        "training_examples": train_rows,
        "training_summary": {key: training.get(key) for key in (
            "pairs", "tokens_trained", "spiking_token_updates",
            "spiking_neural_spike_tokens", "spiking_feature_nonzero_tokens",
            "synaptic_mesh_time_resolved_credit_tokens",
            "synaptic_mesh_time_resolved_credit_ticks", "synaptic_mesh_update_norm_sum",
            "hippocampal_episode_store_attempts", "hippocampal_episodes_trained",
            "physiology_blocked_pairs", "elapsed_sec") if key in training},
        "candidate_ids": candidate_ids,
        "shared_readout_target_columns_including_eval_answers_and_eos": len(shared_columns),
        "conditions": {},
        "elapsed_seconds": None,
    }

    for query_name, prompt in EVAL_PROMPTS.items():
        start = _capture_production_start(assistant, prompt, args.max_tokens)
        fixed_dwell_signal = start["first_dwell"].get("value_signal")
        if fixed_dwell_signal is None:
            raise RuntimeError("Production chat did not expose its first-token dwell signal.")
        query_result = {
            "prompt": prompt,
            "ordinary_free_run": start["free_run"],
            "captured_chat_first_winner": start["chat_first_winner"],
            "captured_first_dwell": start["first_dwell"],
            "fixed_dwell_value_signal": float(fixed_dwell_signal),
            "conditions": {},
        }
        for condition, config in ABLATIONS.items():
            with assistant.evaluation_context():
                _restore_rng(torch, np, start["rng"])
                core.load_language_dynamic_state(start["state"])
                life = core._require_life()
                original_present = life.present

                def fixed_dwell_present(*present_args, **present_kwargs):
                    present_kwargs["dwell_value_signal"] = float(fixed_dwell_signal)
                    return original_present(*present_args, **present_kwargs)

                life.present = fixed_dwell_present
                try:
                    token_ids, logits, out, _l5 = core._language_token_distribution(
                        start["query"], [], 0,
                        use_tdr=config["use_tdr"], ablation=dict(config["ablation"]))
                finally:
                    life.present = original_present
                logits = logits.detach().float()
                sorted_idx = torch.argsort(logits, descending=True)[:10].tolist()
                top10 = [{"token": core.decode_token(int(token_ids[i])),
                          "token_id": int(token_ids[i]), "logit": float(logits[i])}
                         for i in sorted_idx]
                by_name = {}
                for name, token_id in candidate_ids.items():
                    by_name[name] = {
                        "token_id": token_id,
                        "logit": (float(logits[token_ids.index(token_id)])
                                  if token_id in token_ids else None),
                        "rank": _rank(logits, token_ids, token_id),
                    }
                query_result["conditions"][condition] = {
                    "winner": top10[0]["token"],
                    "top10": top10,
                    "candidate_scores": by_name,
                    "spike_count": float(out.spike_count_window.sum()),
                    "dwell_telemetry": dict(getattr(out, "dwell_telemetry", {}) or {}),
                    "context_norms": dict(getattr(core, "_last_mesh_context", {}) or {}),
                    "tdr": {
                        "context_injected": bool((getattr(core, "_last_tdr_report", {}) or {}).get("context_injected", False)),
                        "context_norm": float((getattr(core, "_last_tdr_report", {}) or {}).get("context_norm", 0.0) or 0.0),
                        "budget": int((getattr(core, "_last_tdr_report", {}) or {}).get("budget", 0) or 0),
                        "selected_count": len((getattr(core, "_last_tdr_report", {}) or {}).get("selected_tokens", ())),
                        "pool_c_selected": int((getattr(core, "_last_tdr_report", {}) or {}).get("pool_c_selected", 0) or 0),
                    },
                    "chemistry": {
                        "enabled": bool((getattr(core, "last_chemistry_actuation", {}) or {}).get("enabled", False)),
                        "status": str((getattr(core, "last_chemistry_actuation", {}) or {}).get("status", "unknown")),
                        "direct_token_logit_actuation": bool((getattr(core, "last_chemistry_actuation", {}) or {}).get("direct_token_logit_actuation", False)),
                    },
                    "syntax": dict(getattr(core, "last_ba44_syntax_report", {}) or {}),
                }
        full_winner = query_result["conditions"]["full"]["winner"]
        if full_winner != start["chat_first_winner"]:
            query_result["replay_matches_chat_first_winner"] = False
        else:
            query_result["replay_matches_chat_first_winner"] = True
        report["conditions"][query_name] = query_result

    report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "elapsed_seconds": report["elapsed_seconds"],
        "training_summary": report["training_summary"],
        "candidate_ids": candidate_ids,
        "results": {
            q: {
                "chat_first": x["captured_chat_first_winner"],
                "replay_matches": x["replay_matches_chat_first_winner"],
                "winners": {k: v["winner"] for k, v in x["conditions"].items()},
                "candidate_ranks": {
                    k: {n: score["rank"] for n, score in v["candidate_scores"].items()}
                    for k, v in x["conditions"].items()
                },
            }
            for q, x in report["conditions"].items()
        },
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
