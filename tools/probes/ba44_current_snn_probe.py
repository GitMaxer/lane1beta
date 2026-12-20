"""Run a small on/off BA44 probe on the current, freshly constructed SNN."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

import torch

from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14


def main() -> int:
    core = ZiwagoPureSynapticDialogueOrganismV14(
        root=ROOT, workers=1, cpu_threads=4, seed=20261119)
    core.ba44_syntax_enabled = True
    core.ba44_syntax_gain = float(core.ba44_syntax_bridge.SNN_SYNTAX_GAIN)

    prefix_text = "The company who's stated goals"
    prompt = "What do the company's stated goals include?"
    prefix = core.encode_text(prefix_text)
    query_ids = core.encode_text(prompt)
    candidate_ids = list(dict.fromkeys(
        prefix + core.encode_text(" include he") + [core.eos_token_id]))
    for token_id in candidate_ids:
        core.dendritic_plateau_readout._ensure_token_col(token_id)

    q_vec = core.compute_stimulus_vec64(query_ids)
    frame_context, frame_state = core.ba44_syntax_bridge.snn_frame_context(
        q_vec, prefix, core.decode_token, core.get_vec64)

    dynamic_state = core.export_language_dynamic_state(include_synapse_matrices=False)
    runs = {}
    for enabled in (True, False):
        core.load_language_dynamic_state(dynamic_state)
        core.ba44_syntax_enabled = enabled
        token_ids, logits, token_moe, _ = core._language_token_distribution(
            q_vec, prefix, len(prefix), use_tdr=True)
        take = min(5, int(logits.numel()))
        top = torch.topk(logits.detach().float(), take)
        runs["on" if enabled else "off"] = {
            "enabled": enabled,
            "candidate_count": len(token_ids),
            "tdr_report": core._last_tdr_report,
            "syntax_report": dict(core.last_ba44_syntax_report),
            "cortical_spike_sum": float(token_moe.combined_spikes.detach().float().sum()),
            "cortical_l5_norm": float(token_moe.combined_l5_drive.detach().float().norm()),
            "spiking_feature_norm": float(core.spiking_language_loop.last_features.detach().float().norm()),
            "top5": [{"token_id": int(token_ids[int(i)]),
                      "text": core.decode_token(token_ids[int(i)]),
                      "logit": float(score)}
                     for score, i in zip(top.values.tolist(), top.indices.tolist())],
            "logits_by_token": {str(token_id): float(score)
                                for token_id, score in zip(token_ids, logits.detach().float().tolist())},
        }

    on_scores = runs["on"]["logits_by_token"]
    off_scores = runs["off"]["logits_by_token"]
    shared = sorted(set(on_scores) & set(off_scores))
    delta = [abs(on_scores[token_id] - off_scores[token_id]) for token_id in shared]
    core.load_language_dynamic_state(dynamic_state)
    core.ba44_syntax_enabled = True
    free_prefix = list(prefix)
    free_run_steps = []
    for step in range(4):
        token_ids, logits, token_moe, _ = core._language_token_distribution(
            q_vec, free_prefix, len(free_prefix), use_tdr=True)
        if not token_ids or not logits.numel():
            free_run_steps.append({"step": step, "termination": "empty_distribution"})
            break
        selected = int(logits.argmax().item())
        token_id = int(token_ids[selected])
        free_run_steps.append({
            "step": step,
            "token_id": token_id,
            "token": core.decode_token(token_id),
            "cortical_spike_sum": float(token_moe.combined_spikes.detach().float().sum()),
            "spiking_feature_norm": float(core.spiking_language_loop.last_features.detach().float().norm()),
            "syntax_state": dict(core.last_ba44_syntax_report),
        })
        if token_id == int(core.eos_token_id):
            break
        free_prefix.append(token_id)
    print(json.dumps({
        "stage": "complete",
        "checkpoint": None,
        "weights": "fresh_current_architecture",
        "prefix_text": prefix_text,
        "prefix_decoded": core.decode_tokens(prefix),
        "frame_state": frame_state,
        "frame_context_norm": float(frame_context.detach().float().norm()),
        "target_include_ids": core.encode_text(" include"),
        "on_off_shared_candidates": len(shared),
        "on_off_mean_abs_logit_delta": sum(delta) / max(1, len(delta)),
        "on_off_max_abs_logit_delta": max(delta, default=0.0),
        "gold_seeded_free_run": {
            "initial_prefix": prefix_text,
            "continuation": core.decode_tokens(free_prefix[len(prefix):]),
            "steps": free_run_steps,
        },
        "runs": runs,
    }, ensure_ascii=False, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
