#!/usr/bin/env python3
"""Compare fast/full token paths and the seven-branch cortical tree.

Runs only on a caller-supplied checkpoint and held-out acceptance set. The
teacher-forced EOS score is reported separately from free-run stopping. The
current SNN does not expose a per-token role head, so the probe reports a
small deterministic BA44 frame-state sentinel score instead of inventing a
role-accuracy metric.

Run through tools/limited_run.py on this Windows workstation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_CHECKPOINT = Path(
    r"D:\Ziwago18-storage\Produce\checkpoints\ziwago_v20_candidate_1794861398273957700.pt"
)
DEFAULT_ACCEPTANCE = Path(
    r"D:\Ziwago18-storage\data\hf\squad\language_v19_v9_squadfull\acceptance.json"
)


def emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def install_condition(core, full_path: bool, ablate_tree: bool, counters: dict[str, int]) -> None:
    import torch

    if full_path:
        core._inference_cortical_step = core._cortical_step

    if core.life.hippo is not None:
        original_tick = core.life.hippo.tick

        def counted_hippo_tick(*args, **kwargs):
            counters["hippocampus_ticks"] += 1
            return original_tick(*args, **kwargs)

        core.life.hippo.tick = counted_hippo_tick

    for col in core.moe_cortex.columns:
        dendrite = col.dendrite
        original_step = dendrite.step

        def counted_tree_step(x_in, soma_spikes, apical_potential=None, dt=1.0,
                              _original=original_step):
            counters["dendritic_tree_calls"] += 1
            if ablate_tree:
                return torch.zeros_like(soma_spikes)
            return _original(x_in, soma_spikes, apical_potential=apical_potential, dt=dt)

        dendrite.step = counted_tree_step


def eos_f1(core, prompt: str, reference: str, max_positions: int) -> dict[str, Any]:
    prompt_ids = core.encode_text(prompt)
    q_raw = core.compute_stimulus_vec64(prompt_ids)
    q_vec, _, _ = core._prepare_language_query(prompt, q_raw, use_ngrams=False, fast=True)
    targets = core.encode_text(reference)
    eos_id = int(core.eos_token_id)
    evaluated = min(len(targets) + 1, int(max_positions))
    tp = fp = fn = 0
    for pos in range(evaluated):
        prefix = targets[:pos]
        token_ids, logits, _, _ = core._language_token_distribution(q_vec, prefix, pos)
        if not token_ids or not logits.numel():
            predicted_eos = False
        else:
            predicted_eos = int(token_ids[int(logits.argmax().item())]) == eos_id
        gold_eos = pos == len(targets)
        if gold_eos and predicted_eos:
            tp += 1
        elif gold_eos:
            fn += 1
        elif predicted_eos:
            fp += 1
    eligible = len(targets) < int(max_positions)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"eligible": eligible, "reference_tokens": len(targets), "positions": evaluated,
            "tp": tp, "fp": fp, "fn": fn, "precision": precision,
            "recall": recall, "f1": f1}


def frame_state_sentinels(core) -> dict[str, Any]:
    bridge = core.ba44_syntax_bridge
    fixtures = [
        ("The company who stated goals", 1, True),
        ("The company who stated goals include", 0, False),
    ]
    rows = []
    exact = 0
    for text, expected_depth, expected_closure in fixtures:
        ids = core.encode_text(text)
        q = core.compute_stimulus_vec64(ids)
        context, state = bridge.snn_frame_context(q, ids, core.decode_token, core.get_vec64)
        matched = (int(state["stack_depth"]) == expected_depth
                   and bool(state["closure_ready"]) is expected_closure)
        exact += int(matched)
        rows.append({"text": text, "expected_stack_depth": expected_depth,
                     "expected_closure_ready": expected_closure,
                     "observed_stack_depth": int(state["stack_depth"]),
                     "observed_closure_ready": bool(state["closure_ready"]),
                     "state": state, "matched": matched,
                     "context_norm": float(context.norm().item())})
    return {"metric": "frame_state_sentinel_exact_accuracy",
            "accuracy": exact / len(fixtures), "correct": exact,
            "cases": len(fixtures), "rows": rows,
            "role_accuracy_available": False,
            "role_accuracy_reason": "The live SNN exposes no per-token role prediction head."}


def run_variant(assistant, rows: list[dict], mode: str, ablate_tree: bool,
                max_tokens: int, limit: int) -> dict[str, Any]:
    core = assistant.organism
    full_path = mode == "full"
    results = []
    eos_totals = {"tp": 0, "fp": 0, "fn": 0, "eligible": 0}
    for row in rows[:limit]:
        counters = {"hippocampus_ticks": 0, "dendritic_tree_calls": 0}
        prompt = str(row["prompt"])
        reference = str(row["reference"])
        with assistant.evaluation_context():
            install_condition(core, full_path, ablate_tree, counters)
            t0 = time.perf_counter()
            generated = core.pure_neural_generate_response(
                prompt, max_tokens=max_tokens, use_ngrams=False,
                enable_active_inference=False, enable_episode_chain=False)
            generation_seconds = time.perf_counter() - t0
            syntax_trace = list(getattr(core, "last_ba44_syntax_trace", []))
        counters_eos = {"hippocampus_ticks": 0, "dendritic_tree_calls": 0}
        with assistant.evaluation_context():
            install_condition(core, full_path, ablate_tree, counters_eos)
            forced = eos_f1(core, prompt, reference,
                            int(core.dendritic_plateau_readout.max_pos))
        for key in ("tp", "fp", "fn"):
            eos_totals[key] += int(forced[key])
        eos_totals["eligible"] += int(forced["eligible"])
        results.append({
            "prompt": prompt,
            "reference": reference,
            "answer": str(generated.get("pure_weight_generated_response",
                                        generated.get("response_text", ""))),
            "generation_kind": str(generated.get("generation_kind", "")),
            "finish_reason": str(generated.get("generation_finish_reason",
                                               generated.get("finish_reason", ""))),
            "stopped_by_learned_eos": bool(generated.get("stopped_by_learned_eos", False)),
            "generated_tokens": int(generated.get("generated_tokens_count", 0)),
            "generation_seconds": round(generation_seconds, 3),
            "generation_hippocampus_ticks": counters["hippocampus_ticks"],
            "generation_dendritic_tree_calls": counters["dendritic_tree_calls"],
            "teacher_forced_eos": forced,
            "teacher_forced_hippocampus_ticks": counters_eos["hippocampus_ticks"],
            "teacher_forced_dendritic_tree_calls": counters_eos["dendritic_tree_calls"],
            "ba44_syntax_steps": len(syntax_trace),
        })
    precision = eos_totals["tp"] / max(1, eos_totals["tp"] + eos_totals["fp"])
    recall = eos_totals["tp"] / max(1, eos_totals["tp"] + eos_totals["fn"])
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {
        "mode": mode, "dendritic_tree_ablation": bool(ablate_tree),
        "cases": len(results), "mean_generation_seconds": round(
            sum(r["generation_seconds"] for r in results) / max(1, len(results)), 3),
        "learned_eos_stops": sum(int(r["stopped_by_learned_eos"]) for r in results),
        "eos_f1": {**eos_totals, "precision": precision, "recall": recall, "f1": f1},
        "generation_hippocampus_ticks": sum(
            r["generation_hippocampus_ticks"] for r in results),
        "generation_dendritic_tree_calls": sum(
            r["generation_dendritic_tree_calls"] for r in results),
        "episodes_saved_during_generation": 0,
        "role_accuracy": None,
        "role_accuracy_reason": "No per-token role head exists in the live SNN path.",
        "frame_state_sentinels": frame_state_sentinels(core),
        "answers": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--acceptance", type=Path, default=DEFAULT_ACCEPTANCE)
    parser.add_argument("--modes", default="fast,full")
    parser.add_argument("--include-tree-ablation", action="store_true")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261119)
    args = parser.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    import torch
    torch.set_num_threads(4)
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    rows = json.loads(args.acceptance.read_text(encoding="utf-8"))
    started = time.perf_counter()
    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=args.checkpoint, workers=1, cpu_threads=4,
        seed=args.seed, runtime_version=20)
    core = assistant.organism
    ro = core.dendritic_plateau_readout
    # Keep short held-out references so EOS can be evaluated at the terminal
    # gold position inside the trained positional window.
    eligible = []
    for row in rows:
        reference = str(row.get("reference", ""))
        n = len(core.encode_text(reference))
        if 1 <= n < int(ro.max_pos):
            eligible.append((n, row))
    eligible.sort(key=lambda item: item[0])
    eligible_rows = [row for _, row in eligible]
    selected = eligible_rows[: max(1, args.limit)]
    variants = []
    for mode in [part.strip().lower() for part in args.modes.split(",") if part.strip()]:
        if mode not in {"fast", "full"}:
            raise ValueError(f"unsupported mode: {mode}")
        variants.append((mode, False))
        if args.include_tree_ablation:
            variants.append((mode, True))
    emit({"stage": "loaded", "checkpoint": str(args.checkpoint),
          "active_vocab": len(ro.col_to_tok), "max_pos": ro.max_pos,
          "acceptance_records": len(rows), "eligible_eos_records": len(eligible_rows),
          "selected": len(selected), "variants": variants,
          "load_seconds": round(time.perf_counter() - started, 3)})
    summaries = [run_variant(assistant, selected, mode, ablate, args.max_tokens, args.limit)
                 for mode, ablate in variants]
    emit({"stage": "summary", "checkpoint": str(args.checkpoint),
          "architecture_version": str(getattr(assistant.genesis, "version", "unknown")),
          "elapsed_seconds": round(time.perf_counter() - started, 3),
          "summaries": summaries})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
