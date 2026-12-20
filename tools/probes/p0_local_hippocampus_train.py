#!/usr/bin/env python3
"""Train only hippocampal episode storage on one diagnostic pair, in memory only."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _memory_state(core) -> dict:
    life = core.life
    hippo = getattr(life, "hippo", None)
    episodic = getattr(hippo, "episodic", None)
    episodes = list(getattr(episodic, "episodes", []))
    epochs = list(getattr(episodic, "episode_epochs", []))
    dht = getattr(episodic, "vsa_dht", None)
    payload_rows = []
    for index, episode in enumerate(episodes):
        payload = episode[5] if len(episode) > 5 and isinstance(episode[5], dict) else {}
        if not payload:
            continue
        target_ids = payload.get("target_ids", [])
        payload_rows.append({
            "episode_index": index,
            "epoch": int(epochs[index]) if index < len(epochs) else None,
            "key_sha256": (hashlib.sha256(str(payload.get("key", "")).encode("utf-8"))
                           .hexdigest()),
            "target_count": len(target_ids),
            "dht_episode_id": payload.get("dht_episode_id"),
            "concept_count": len(payload.get("concepts", [])),
        })
    out = getattr(life, "_last_hippo", None)
    if out is None:
        retrieval = None
    else:
        predicted = getattr(out, "predicted_next", None)
        retrieval = {
            "recalled_episode_ids": [int(i) for i in getattr(out, "recalled_episode_ids", [])],
            "recall_scores": [float(v) for v in getattr(out, "recall_scores", [])],
            "predicted_next_norm": (float(predicted.detach().float().norm())
                                    if predicted is not None else None),
            "resonance": float(getattr(out, "resonance", 0.0)),
        }
    return {
        "episodes": len(episodes), "language_payload_count": len(payload_rows),
        "episode_epochs": epochs, "language_payloads": payload_rows,
        "vsa_dht_episode_count": len(getattr(dht, "episodes_vsa", {})),
        "vsa_dht_next_episode_id": int(getattr(dht, "next_ep_id", 0)),
        "unlinked_language_payload_count": sum(
            row["dht_episode_id"] is None for row in payload_rows),
        "last_hippocampus_retrieval": retrieval,
        "fast_inference_refreshed_last_step": bool(
            life.last_tick.get("fast_hippocampus_refreshed", False)),
        "fast_hippocampus_refresh_interval": int(life.fast_hippocampus_refresh_interval),
    }


def _chat_record(assistant, case: dict) -> dict:
    core = assistant.organism
    loop = core.spiking_language_loop
    before = int(getattr(loop, "total_steps", 0))
    previous_trace = getattr(core, "last_token_evidence_trace", None)
    previous_len = len(previous_trace) if isinstance(previous_trace, list) else 0
    with core.evaluation_context():
        answer = dict(assistant.chat(case["prompt"], max_tokens=96) or {})
        text = str(answer.get("pure_weight_generated_response", ""))
        try:
            grounding = dict(assistant.genesis.authority.ground(case["prompt"], text))
        except Exception as exc:  # noqa: BLE001
            grounding = {"grounded": False, "error": f"{type(exc).__name__}: {exc}"}
        current_trace = getattr(core, "last_token_evidence_trace", None)
        traces = (current_trace[previous_len:] if current_trace is previous_trace else current_trace)
        traces = [dict(row) for row in traces if isinstance(row, dict)] if isinstance(traces, list) else []
        return {
            "prompt": case["prompt"], "answer": text,
            "generation_route": answer.get("generation_route"),
            "main_beam_entered": answer.get("main_beam_entered"),
            "main_beam_tokens": answer.get("main_beam_tokens"),
            "finish_reason": answer.get("finish_reason"),
            "ca3_top1_resonance": answer.get("ca3_top1_resonance"),
            "pre_sanitizer_draft": answer.get("pre_sanitizer_draft"),
            "response_passport": answer.get("response_passport", {}),
            "grounding": grounding,
            "decoder_trace": traces,
            "spiking_loop_steps": int(getattr(loop, "total_steps", 0)) - before,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--train-case-index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    torch.set_num_threads(4)
    from ziwago.app.data import TokenizedDialogPair
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    raw = json.loads(args.cases.read_text(encoding="utf-8"))
    cases = raw.get("cases", raw) if isinstance(raw, dict) else raw
    train_case = cases[args.train_case_index]
    train_prompt = str(train_case.get("prompt", train_case.get("question", "")))
    train_response = str(train_case.get("reference", train_case.get("response", "")))
    if not train_prompt or not train_response:
        raise SystemExit("Training diagnostic needs a non-empty prompt and reference.")

    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=args.checkpoint, workers=1, cpu_threads=4,
        seed=20261120, runtime_version=20)
    core = assistant.organism
    before_state = _memory_state(core)
    pair = TokenizedDialogPair(
        source_dataset="squad_local_diagnostic",
        stimulus_ids=core.encode_text(train_prompt),
        response_ids=core.encode_text(train_response),
        quality_reward_hint=1.0,
    )
    if any(token not in core.dendritic_plateau_readout.tok_to_col
           for token in pair.response_ids):
        raise SystemExit("Training response contains tokens outside the checkpoint readout vocabulary.")

    started = time.perf_counter()
    training = core.train_wave_with_neuromodulator_reward(
        [pair], wave_idx=20261121, training_modules={"hippocampus"})
    training_elapsed = round(time.perf_counter() - started, 3)
    after_state = _memory_state(core)
    teacher_forced_after = core.teacher_forced_likelihood(
        train_prompt, train_response, top_k=5, use_tdr=True)

    after_chats = [_chat_record(assistant, case) for case in cases]
    result = {
        "experiment": "isolated_hippocampus_one_pair_no_checkpoint_save",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "cases_path": str(args.cases),
        "cases_sha256": _sha256(args.cases),
        "training_pair": {
            "case_index": args.train_case_index,
            "prompt": train_prompt, "reference": train_response,
            "family_id": train_case.get("family_id"),
            "stimulus_tokens": len(pair.stimulus_ids),
            "response_tokens": len(pair.response_ids),
        },
        "training_modules": ["hippocampus"],
        "training_elapsed_seconds": training_elapsed,
        "training_report": {key: training.get(key) for key in (
            "training_modules", "hippocampal_episodes_trained", "physiology_blocked_pairs",
            "hippocampal_episode_store_attempts", "tokens", "tokens_trained",
            "module_updates", "chemistry_actuation_enabled",
        )},
        "restore_migrations": dict(getattr(core, "restore_migrations", {})),
        "memory_before": before_state,
        "memory_after": after_state,
        "teacher_forced_tdr_after": {key: teacher_forced_after.get(key) for key in (
            "available", "reason", "token_count", "mean_nll", "top1_accuracy",
            "top_k_accuracy", "candidate_misses", "pool_c_candidate_count",
            "pool_c_selected_count", "pool_c_argmax_changes", "pool_c_active_steps",
            "pool_c_argmax_change_rate", "termination", "token_rank_trace",
        )},
        "chat_after_training": after_chats,
        "checkpoint_saved": False,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "hippocampal_episodes_trained": training.get("hippocampal_episodes_trained"),
        "language_payloads_before": before_state["language_payload_count"],
        "language_payloads_after": after_state["language_payload_count"],
        "pool_c_candidates": teacher_forced_after.get("pool_c_candidate_count"),
        "pool_c_argmax_changes": teacher_forced_after.get("pool_c_argmax_changes"),
        "chat_cases": len(after_chats), "output": str(args.output),
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
