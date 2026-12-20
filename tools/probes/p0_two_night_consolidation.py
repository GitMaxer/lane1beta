#!/usr/bin/env python3
"""Matched two-cohort hippocampus/sleep versus awake-tick probe.

Both modes load the same checkpoint and store the same two language episodes.
The sleep arm runs two requested organism sleep cycles. The control arm spends
the same number of organism ticks awake between the same training events.
No checkpoint is saved and no generation weights are updated by this probe.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

COHORTS = [
    {
        "name": "A",
        "prompt": "Which part of Beyoncé's music does she not formulate herself?",
        "response": "However, she does not formulate beats herself, but typically comes up with melodies and ideas during production, sharing them with producers.",
    },
    {
        "name": "B",
        "prompt": "Does Beyoncé make her song beats herself, or does someone else?",
        "response": "However, she does not formulate beats herself, but typically comes up with melodies and ideas during production, sharing them with producers.",
    },
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _float_norm(value) -> float | None:
    try:
        return float(value.detach().float().norm())
    except (AttributeError, TypeError, ValueError):
        return None


def memory_snapshot(core) -> dict:
    life = core.life
    hippo = life.hippo
    episodic = hippo.episodic
    dht = episodic.vsa_dht
    payloads = []
    for index, episode in enumerate(episodic.episodes):
        payload = episode[5] if len(episode) > 5 and isinstance(episode[5], dict) else {}
        if not payload:
            continue
        payloads.append({
            "episode_index": index,
            "epoch": int(episodic.episode_epochs[index]) if index < len(episodic.episode_epochs) else None,
            "dht_episode_id": payload.get("dht_episode_id"),
            "target_count": len(payload.get("target_ids", [])),
            "key_sha256": hashlib.sha256(str(payload.get("key", "")).encode()).hexdigest(),
        })
    return {
        "episode_count": len(episodic.episodes),
        "language_payload_count": len(payloads),
        "dht_episode_count": len(dht.episodes_vsa),
        "dht_next_id": int(dht.next_ep_id),
        "episode_epoch_histogram": {str(k): v for k, v in sorted(Counter(
            int(x) for x in episodic.episode_epochs).items())},
        "payloads": payloads,
        "w_ca3_seq_norm": _float_norm(episodic.w_ca3_seq),
        "w_semantic_graph_norm": _float_norm(episodic.w_semantic_graph),
        "w_dend_out_norm": _float_norm(core.dendritic_plateau_readout.w_dend_out),
        "w_swr_dend_out_norm": _float_norm(core.dendritic_plateau_readout.w_swr_dend_out),
        "tick": int(core.chemistry.tick),
        "phase": str(core.chemistry.phase),
        "awake": bool(core.chemistry.is_awake),
        "sleep_pressure": float(core.chemistry.s.ado),
    }


def train_one(core, row: dict, wave_idx: int) -> dict:
    from ziwago.app.data import TokenizedDialogPair

    prompt_ids = core.encode_text(row["prompt"])
    response_ids = core.encode_text(row["response"])
    missing = [int(t) for t in response_ids if t not in core.dendritic_plateau_readout.tok_to_col]
    if missing:
        return {"name": row["name"], "status": "response_tokens_outside_readout", "missing_token_ids": missing[:16]}
    pair = TokenizedDialogPair(
        source_dataset="p0_synthetic_paraphrase_from_squad_beyonce",
        stimulus_ids=prompt_ids,
        response_ids=response_ids,
        quality_reward_hint=1.0,
    )
    report = core.train_wave_with_neuromodulator_reward(
        [pair], wave_idx=wave_idx, training_modules={"hippocampus"})
    return {
        "name": row["name"],
        "prompt": row["prompt"],
        "pair_status": "synthetic paraphrase of a source-backed in-sample fact; not held-out",
        "source_fact": "SQuAD train question_id 56beb67d3aeaaa14008c929a",
        "report": {key: report.get(key) for key in (
            "hippocampal_episode_store_attempts", "hippocampal_episodes_trained",
            "physiology_blocked_pairs", "module_updates", "mean_plasticity_gate_f_mod")},
    }


def cycle_metrics(result: dict, tick_delta: int, assistant,
                  sleep_segments: list[dict] | None = None) -> dict:
    hippo = result.get("hippocampus_sleep", {})
    rem = hippo.get("rem", {}) if isinstance(hippo, dict) else {}
    swr = result.get("hippocampus_swr_cortical_write", {})
    cortical = result.get("cortical_tagged_replay", {})
    physiology = assistant.organism.chemistry.telemetry()
    return {
        "completed": bool(result.get("completed")),
        "phase_after": result.get("phase"),
        "budget_ticks": result.get("budget_ticks"),
        "ticks_elapsed": int(tick_delta),
        "sleep_segments": list(sleep_segments or []),
        "budget_exhausted": bool(result.get("budget_exhausted")),
        "sleep_pressure_after": result.get("sleep_pressure_after"),
        "swr_gate": result.get("hippocampus_swr_gate", {}),
        "language_swr_write": swr,
        "hippocampus_rem": rem,
        "world_graph_rem": result.get("rem", {}),
        "cortical_sws": result.get("cortical_sws_consolidation", {}),
        "cortical_tagged_replay": cortical,
        "cortical_rem_sprouting": result.get("cortical_rem_sprouting", {}),
        "sws_homeostasis": result.get("sws_homeostasis", {}),
        "final_physiology": {key: physiology.get(key) for key in (
            "process_s", "lactate", "vlpo", "ox", "ach", "phase",
            "phase_elapsed_ms", "awake")},
        "final_pool_means": {
            "atp": float(assistant.organism.chemistry.zone_atp.mean()),
            "zone_ado": float(assistant.organism.chemistry.zone_ado.mean()),
            "zone_load": float(assistant.organism.chemistry.zone_load.mean()),
        },
        "final_last_inputs": dict(assistant.organism.chemistry.last_inputs),
        "final_life_tick": dict(assistant.organism.life.last_tick),
        "final_interoception": assistant.organism.life._intero_telemetry(),
        "chemistry_phase_events_tail": list(
            assistant.organism.chemistry.phase_events[-8:]),
    }


def awake_interval(assistant, tick_target: int) -> dict:
    import torch

    core = assistant.organism
    life = core.life
    before = int(core.chemistry.tick)
    # A natural awake interval accumulates interoceptive Process S and this
    # checkpoint enters NREM after only 1,171 ticks. For a matched *awake*
    # control, temporarily turn off only that interoceptive sleep-pressure
    # source; all ordinary chemistry, cortex and memory ticks still run.
    intero_sleep_gain = float(life.cfg.intero_sleep_gain)
    life.cfg.intero_sleep_gain = 0.0
    zero = torch.zeros(core.moe_cortex.n_in)
    try:
        for _ in range(tick_target):
            if not core.chemistry.is_awake:
                break
            life.tick(core, zero)
    finally:
        life.cfg.intero_sleep_gain = intero_sleep_gain
    elapsed = int(core.chemistry.tick) - before
    return {"tick_target": tick_target, "ticks_elapsed": elapsed,
            "completed_awake": elapsed == tick_target and core.chemistry.is_awake,
            "phase_after": str(core.chemistry.phase),
            "sleep_pressure_after": float(core.chemistry.s.ado),
            "intero_sleep_pressure_suppressed": True,
            "intero_sleep_gain_restored": float(life.cfg.intero_sleep_gain)}


def answer_probe(assistant) -> list[dict]:
    """Evaluate the A/B questions from the final state without changing it."""
    answers = []
    for cohort in COHORTS:
        # Give each query the same post-intervention starting state. The
        # evaluation context suppresses learning and restores runtime state.
        with assistant.evaluation_context():
            result = assistant.chat(cohort["prompt"], max_tokens=32)
            passport = result.get("response_passport", {})
            grounding = passport.get("grounding", {})
            answers.append({
                "name": cohort["name"],
                "prompt": cohort["prompt"],
                "response": str(result.get("pure_weight_generated_response", "")),
                "generation_route": result.get("generation_route"),
                "grounded": bool(result.get("grounded", False)),
                "grounding_evidence_kind": grounding.get("evidence_kind"),
                "grounding_source_count": len(passport.get("sources", [])),
                "selected_action": result.get("basal_ganglia_selected_action"),
                "ca3_top1_resonance": result.get("ca3_top1_resonance"),
                "main_beam_entered": result.get("main_beam_entered"),
                "main_beam_tokens": result.get("main_beam_tokens"),
                "pre_sanitizer_draft": result.get("pre_sanitizer_draft"),
                "generation_finish_reason": result.get("generation_finish_reason"),
                "query_state_restored": True,
            })
    return answers


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mode", choices=("sleep", "awake"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-sleep-ticks", type=int, default=4096,
                        help="Total tick budget per sleep cycle; runs in chunks no larger than the organism's configured cap.")
    parser.add_argument("--awake-ticks", type=int, nargs=2,
                        help="Measured sleep-arm tick counts for intervals A and B.")
    args = parser.parse_args()
    if args.mode == "awake" and (not args.awake_ticks or any(t < 1 for t in args.awake_ticks)):
        parser.error("--mode awake requires two positive --awake-ticks values from the sleep arm")

    import torch
    torch.set_num_threads(4)
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    started = time.perf_counter()
    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=args.checkpoint, workers=1, cpu_threads=4,
        seed=20261121, runtime_version=20)
    core = assistant.organism
    baseline = memory_snapshot(core)
    stages = [{"stage": "baseline", "memory": baseline}]
    training = []
    interventions = []
    for idx, cohort in enumerate(COHORTS):
        training.append(train_one(core, cohort, wave_idx=202611210 + idx))
        if training[-1].get("report", {}).get("physiology_blocked_pairs", 0):
            stages.append({"stage": f"after_train_{cohort['name']}", "memory": memory_snapshot(core)})
            break
        stages.append({"stage": f"after_train_{cohort['name']}", "memory": memory_snapshot(core)})

        if args.mode == "sleep":
            before_tick = int(core.chemistry.tick)
            if args.max_sleep_ticks < 1:
                parser.error("--max-sleep-ticks must be positive")
            remaining = args.max_sleep_ticks
            sleep_segments = []
            sleep_result = {}
            while remaining > 0 and (not sleep_segments or not core.chemistry.is_awake):
                chunk = min(remaining, int(core.life.cfg.max_sleep_ticks))
                segment_before = int(core.chemistry.tick)
                sleep_result = assistant.genesis.sleep_cycle(
                    wave_idx=202611210 + idx,
                    requested=(len(sleep_segments) == 0), max_ticks=chunk)
                segment_ticks = int(core.chemistry.tick) - segment_before
                sleep_segments.append({
                    "requested_ticks": chunk,
                    "elapsed_ticks": segment_ticks,
                    "phase_after": str(core.chemistry.phase),
                    "awake_after": bool(core.chemistry.is_awake),
                })
                remaining -= segment_ticks
                if segment_ticks <= 0 or sleep_result.get("completed"):
                    break
            tick_delta = int(core.chemistry.tick) - before_tick
            interventions.append({"stage": f"sleep_{idx + 1}",
                                  "cycle": cycle_metrics(sleep_result, tick_delta, assistant,
                                                         sleep_segments=sleep_segments)})
            stages.append({"stage": f"after_sleep_{idx + 1}", "memory": memory_snapshot(core)})
            if not sleep_result.get("completed"):
                break
        else:
            target = int(args.awake_ticks[idx])
            awake_result = awake_interval(assistant, target)
            interventions.append({"stage": f"awake_interval_{idx + 1}", **awake_result})
            stages.append({"stage": f"after_awake_{idx + 1}", "memory": memory_snapshot(core)})
            if not awake_result["completed_awake"]:
                break

    result = {
        "experiment": "p0_two_cohort_sleep_vs_awake_tick_probe",
        "mode": args.mode,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "checkpoint_modified": False,
        "cohort_definition": "two source-anchored synthetic paraphrases with the same known answer; in-sample mechanistic probe, not independent/generalization evidence",
        "requested_sleep_tick_budget": args.max_sleep_ticks,
        "training": training,
        "interventions": interventions,
        "stages": stages,
        "restore_migrations_summary": {
            key: value for key, value in getattr(core, "restore_migrations", {}).items()
            if key in ("language_episode_dht_links", "synaptic_polarity", "spiking_feature_telemetry")
        },
        "answer_probe": answer_probe(assistant),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "checkpoint_saved": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"mode": args.mode,
                      "episodes": stages[-1]["memory"]["episode_count"] if stages else None,
                      "interventions": interventions,
                      "output": str(args.output)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
