#!/usr/bin/env python3
"""One-pair, from-scratch diagnostic for the live v20 spiking token path."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SAMPLES = (
    (
        "What is the capital of Japan?",
        "Tokyo is the capital of Japan.",
        "hf:OpenAssistant/oasst2@train:capital-japan",
    ),
    (
        'Give me some synonyms for "problem"',
        "Here are some synonyms for \"problem\": Issue, Difficulty, Challenge, "
        "Obstacle, Dilemma, Predicament, Complication, Trouble, Hurdle, Snag, "
        "Barrier, Setback, Crisis, Conundrum, Quandary.",
        "hf:OpenAssistant/oasst2@train:synonyms-problem",
    ),
    (
        "What software do you recommend for pixel art?",
        "Pixel art can be created with any raster image editor. Popular image editors "
        "include Photoshop, GIMP, and Krita. Other programs which are more specialized "
        "for the creation of pixel art are also available. Some of these include "
        "Aseprite, Pyxel Edit, and Piskel.",
        "hf:OpenAssistant/oasst2@train:pixel-art",
    ),
)


def main() -> int:
    import torch

    torch.set_num_threads(4)
    from ziwago.app.data import TokenizedDialogPair
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    started = time.perf_counter()
    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=None, workers=1, cpu_threads=4,
        seed=36036, auto_load_checkpoint=False, runtime_version=20,
    )
    core = assistant.organism
    before = core.chemistry.telemetry()
    training_rows = []
    for wave_idx, (prompt, response, source) in enumerate(SAMPLES, start=1):
        pair = TokenizedDialogPair(
            source, core.encode_text(prompt), core.encode_text(response),
            quality_reward_hint=2.0,
        )
        trained = core.train_wave_with_neuromodulator_reward(
            [pair], wave_idx=wave_idx, training_modules="spiking,hippocampus")
        training_rows.append({
            "prompt": prompt,
            "response_bpe_tokens": len(pair.response_ids),
            **{key: trained.get(key) for key in (
                "spiking_token_updates", "spiking_zonal_event_tokens",
                "spiking_mesh_winner_tokens", "spiking_eventless_tokens",
                "spiking_zonal_spike_count", "spiking_mesh_winner_count",
                "spiking_readout_update_norm_sum", "physiology_blocked_pairs",
                "hippocampal_episodes_trained", "elapsed_sec")},
            "pair_training_statuses": trained.get("pair_training_statuses"),
        })

    calls = []
    first_target_ids = core.encode_text(SAMPLES[0][1])
    first_target_id = int(first_target_ids[0]) if first_target_ids else None
    first_target_text = core.decode_token(first_target_id) if first_target_id is not None else None
    original = core._language_token_distribution

    def trace(*args, **kwargs):
        token_ids, logits, cortical_out, l5 = original(*args, **kwargs)
        if logits.numel():
            count = min(5, int(logits.numel()))
            indices = torch.topk(logits.detach(), count).indices.tolist()
            target_index = (token_ids.index(first_target_id)
                            if first_target_id is not None and first_target_id in token_ids
                            else None)
            calls.append({
                "prefix": [int(t) for t in (args[1] if len(args) > 1 else kwargs.get("prefix", ()))],
                "top5": [{"token": core.decode_token(int(token_ids[i])),
                          "logit": float(logits[i].detach().float())}
                         for i in indices],
                "zonal_spikes": int(core.spiking_language_loop.last_zonal_spike_count),
                "mesh_winners": int(core.spiking_language_loop.last_mesh_winner_count),
                "feature_norm": float(core.spiking_language_loop.last_feature_norm),
                "first_target_token": first_target_text,
                "first_target_vocab_present": target_index is not None,
                "first_target_logit": (float(logits[target_index].detach())
                                       if target_index is not None else None),
                "first_target_rank": (1 + int((logits.detach() > logits[target_index]).sum())
                                      if target_index is not None else None),
            })
        return token_ids, logits, cortical_out, l5

    core._language_token_distribution = trace
    generated = assistant.chat(SAMPLES[0][0], max_tokens=12)
    after = core.chemistry.telemetry()
    report = {
        "mode": "fresh_v20_three_observed_pair_spiking_recovery_probe",
        "loaded_checkpoint": False,
        "training_samples": [
            {"prompt": prompt, "reference": response,
             "prompt_bpe_tokens": len(core.encode_text(prompt)),
             "response_bpe_tokens": len(core.encode_text(response))}
            for prompt, response, _ in SAMPLES
        ],
        "training_rows": training_rows,
        "first_target": {"token_id": first_target_id, "text": first_target_text},
        "physiology_before": before,
        "training_modules": ["spiking", "hippocampus"],
        "physiology_after": after,
        "generated": generated.get("pure_weight_generated_response", ""),
        "finish_reason": generated.get("generation_finish_reason"),
        "stopped_by_learned_eos": generated.get("stopped_by_learned_eos"),
        "calls": calls[:12],
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
