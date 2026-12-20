#!/usr/bin/env python3
"""Small source ablation across disjoint teacher-forced prompt families.

This compares source-specific trajectories from a shared initial runtime state.
Internal state diverges after each ablated token, so the rows are cumulative
trajectory outcomes, not same-target-state calibration pairs. It does not fit
a reliability model or change source gains. Use tools/limited_run.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mesh_contextual_v2_p3_context_ablation import (  # noqa: E402
    DATA_PATH,
    _context_trace,
    _pattern_deltas,
)
from ziwago.evaluation.mesh_source_reliability import (  # noqa: E402
    assess_source_reliability_fit,
    build_same_state_source_pairs,
)


DEFAULT_GROUP_MAP = {
    4: "logic_riddle_third_daughter",
    20: "musical_instrument_classification",
    24: "natural_event_sunset",
    39: "software_community_contribution",
}
DEFAULT_FIT_GROUPS = [
    "logic_riddle_third_daughter", "musical_instrument_classification",
]
DEFAULT_EVAL_GROUPS = [
    "natural_event_sunset", "software_community_contribution",
]


def _parse_group_map(raw: str) -> dict[int, str]:
    result = {}
    for item in raw.split(","):
        line, sep, family = item.strip().partition("=")
        if not sep or not line.strip() or not family.strip():
            raise ValueError("Group map entries must have the form LINE=family_id")
        line_id = int(line)
        if line_id in result:
            raise ValueError(f"Duplicate line in group map: {line_id}")
        result[line_id] = family.strip()
    if len(set(result.values())) != len(result):
        raise ValueError("Each evaluation line must map to an independent family ID")
    return result


def _csv_set(raw: str) -> set[str]:
    return {item.strip() for item in raw.split(",") if item.strip()}


def _load_selected_pairs(core, lines: set[int]) -> dict[int, dict[str, Any]]:
    selected = {}
    with DATA_PATH.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line_number not in lines:
                continue
            row = json.loads(line)
            instruction = str(row.get("instruction") or "").strip()
            context = str(row.get("context") or "").strip()
            response = str(row.get("response") or "").strip()
            prompt = instruction if not context else f"{instruction}\n{context}"
            prompt_ids = list(core.encode_text(prompt))
            response_ids = list(core.encode_text(response))
            if not (20 <= len(prompt) <= 120 and 24 <= len(response) <= 180
                    and 4 <= len(prompt_ids) <= 64
                    and 2 <= len(response_ids) < core.dendritic_plateau_readout.max_pos):
                raise ValueError(
                    f"Dolly line {line_number} does not satisfy the bounded pair contract: "
                    f"prompt chars/BPE={len(prompt)}/{len(prompt_ids)}, "
                    f"response chars/BPE={len(response)}/{len(response_ids)}")
            selected[line_number] = {
                "line": line_number, "row": row, "prompt": prompt,
                "response": response, "prompt_ids": prompt_ids,
                "response_ids": response_ids,
                "sha256": hashlib.sha256(
                    (prompt + "\n" + response).encode("utf-8")).hexdigest(),
            }
            if len(selected) == len(lines):
                break
    missing = lines - set(selected)
    if missing:
        raise ValueError(f"Dolly lines not found: {sorted(missing)}")
    return selected


def _conditions():
    no_readout = {"readout_core": True, "readout_swr": True,
                  "readout_bank": True}
    isolated_base = {"hippo_pool": True, "ba44": True, "ca3": True}
    return {
        "mesh_only": {
            "use_tdr": False,
            "ablation": {**no_readout, "hippo_pool": True,
                         "ba44": True, "ca3": True},
        },
        "readout_only": {"use_tdr": False, "ablation": {**isolated_base}},
        "tdr_only": {
            "use_tdr": True,
            "ablation": {**no_readout, **isolated_base},
        },
        "episodic_only": {
            "use_tdr": False,
            "ablation": {**no_readout, "ba44": True, "ca3": True},
        },
        "ca3_only": {
            "use_tdr": False,
            "ablation": {**no_readout, "hippo_pool": True, "ba44": True},
        },
        "all_context_sources": {"use_tdr": True, "ablation": {}},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-line", type=int, default=3)
    parser.add_argument(
        "--group-map",
        default=",".join(f"{line}={group}" for line, group in DEFAULT_GROUP_MAP.items()))
    parser.add_argument("--fit-groups", default=",".join(DEFAULT_FIT_GROUPS))
    parser.add_argument("--evaluation-groups", default=",".join(DEFAULT_EVAL_GROUPS))
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "mesh_source_reliability_families_20261127.json")
    args = parser.parse_args()

    group_map = _parse_group_map(args.group_map)
    fit_groups = _csv_set(args.fit_groups)
    evaluation_groups = _csv_set(args.evaluation_groups)
    if fit_groups & evaluation_groups:
        raise ValueError("Fit and evaluation prompt families must be disjoint")
    if fit_groups | evaluation_groups != set(group_map.values()):
        raise ValueError("Every family must belong to exactly one fit/evaluation split")
    if args.train_line in group_map:
        raise ValueError("Training pair cannot be one of the held-out calibration families")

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
        raise RuntimeError("Reliability family probe must start without a checkpoint")

    selected = _load_selected_pairs(core, set(group_map) | {args.train_line})
    train_item = selected[args.train_line]
    heldout_items = {line: selected[line] for line in group_map}
    core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw))
    train_pair = TokenizedDialogPair(
        source_dataset="dolly15k_mesh_reliability_microtrain",
        stimulus_ids=list(train_item["prompt_ids"]),
        response_ids=list(train_item["response_ids"]),
        quality_reward_hint=1.0, split="train")
    training = core.train_wave_with_neuromodulator_reward(
        [train_pair], wave_idx=1, training_modules=["spiking", "dendritic", "hippocampus"])

    conditions = _conditions()
    family_reports = {}
    paired_rows = []
    for line, family in group_map.items():
        item = heldout_items[line]
        results, patterns = {}, {}
        for name, condition in conditions.items():
            results[name], patterns[name] = _context_trace(
                core, item, use_tdr=condition["use_tdr"],
                ablation=condition["ablation"])
        pattern_comparisons = {
            name: _pattern_deltas(patterns["mesh_only"], patterns[name])
            for name in conditions if name != "mesh_only"
        }
        pair_rows = build_same_state_source_pairs(
            {"state_control": "Each condition restores the same dynamic state and RNG.",
             "conditions": results},
            prompt_group_id=family, group_identity="semantic_family")
        paired_rows.extend(pair_rows)
        family_reports[family] = {
            "line_1based": int(line),
            "category": str(item["row"].get("category") or "unknown"),
            "pair_sha256": item["sha256"],
            "prompt_bpe": len(item["prompt_ids"]),
            "response_bpe": len(item["response_ids"]),
            "conditions": results,
            "mesh_pattern_comparisons": pattern_comparisons,
            "source_pair_rows": len(pair_rows),
        }

    readiness = assess_source_reliability_fit(
        paired_rows, fit_groups=fit_groups, evaluation_groups=evaluation_groups)
    report = {
        "schema": "ziwago.mesh_source_reliability_families.v1",
        "purpose": "teacher-forced source-trajectory outcome collection; no gate fitting",
        "intervention_scope": "source_specific_teacher_forced_trajectory",
        "same_initial_state_per_condition": True,
        "same_target_state_before_scoring": False,
        "state_control": (
            "Each condition restores the same initial dynamic state and RNG, then "
            "runs its own full gold-prefix trajectory; branch states diverge after step 0."
        ),
        "checkpoint_loaded": False,
        "seed": int(args.seed),
        "train_pair": {
            "line_1based": int(args.train_line), "sha256": train_item["sha256"],
            "prompt_bpe": len(train_item["prompt_ids"]),
            "response_bpe": len(train_item["response_ids"]),
        },
        "family_split": {
            "fit_groups": sorted(fit_groups),
            "evaluation_groups": sorted(evaluation_groups),
            "unit": "semantic_prompt_family",
        },
        "heldout_families": family_reports,
        "source_reliability_pairs": paired_rows,
        "readiness": readiness,
        "behavior_changed_by_reliability_gate": False,
        "decoder_logits_changed": False,
        "training_summary": {
            key: value for key, value in training.items() if key != "organism"
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "elapsed_seconds": report["elapsed_seconds"],
        "fit_ready": readiness["fit_ready"],
        "readiness_reasons": readiness["reasons"],
        "families": {
            name: {
                "line": family["line_1based"],
                "category": family["category"],
                "source_summary": {
                    source: {
                        "mean_delta_nll_off_minus_on": sum(
                            row["outcome"]["delta_nll_off_minus_on"]
                            for row in paired_rows if row["source"] == source
                            and row["prompt_group_id"] == name)
                        / max(1, sum(row["source"] == source
                                     and row["prompt_group_id"] == name
                                     for row in paired_rows)),
                        "rows": sum(row["source"] == source
                                    and row["prompt_group_id"] == name
                                    for row in paired_rows),
                    }
                    for source in ("readout", "tdr", "episodic", "ca3")
                },
            }
            for name, family in family_reports.items()
        },
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
