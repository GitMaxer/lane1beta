#!/usr/bin/env python3
"""Per-target source interventions from one restored Mesh runtime snapshot.

Each target state is advanced once using the all-sources gold-prefix path.
That exact pretarget snapshot is then restored before the all-sources branch
and each all-sources-minus-one-source branch. This measures a one-step
marginal cue effect conditioned on a shared prefix state, not free-run quality.
Use tools/limited_run.py for execution.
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

from mesh_source_reliability_families import (  # noqa: E402
    DEFAULT_GROUP_MAP,
    DEFAULT_FIT_GROUPS,
    DEFAULT_EVAL_GROUPS,
    _csv_set,
    _load_selected_pairs,
    _parse_group_map,
)
from ziwago.evaluation.mesh_source_reliability import (  # noqa: E402
    assess_source_reliability_fit,
    build_target_step_source_pairs,
)


OFF_BRANCHES = {
    "readout": {"use_tdr": True, "ablation": {
        "readout_core": True, "readout_swr": True, "readout_bank": True}},
    "tdr": {"use_tdr": False, "ablation": {}},
    "episodic": {"use_tdr": True, "ablation": {"hippo_pool": True}},
    "ca3": {"use_tdr": True, "ablation": {"ca3": True}},
}


def _score_branch(core, item, q_vec, position: int, state_snapshot,
                  state_id: str, *, use_tdr: bool,
                  ablation: dict[str, bool], research_shadow: bool = False,
                  research_cue_control=None, research_shared_control=None) -> dict[str, Any]:
    import torch

    core.load_runtime_state(state_snapshot, remove_missing_attributes=True)
    rng_restored = torch.equal(torch.get_rng_state(), state_snapshot["rng"]["torch"])
    if not rng_restored:
        raise RuntimeError("Torch RNG did not restore to the shared pretarget state")
    prefix = item["response_ids"][:position]
    target = int(item["response_ids"][position])
    token_ids, logits, out, _ = core._language_token_distribution(
        q_vec, prefix, position, use_tdr=use_tdr, ablation=ablation,
        capture_channel_norms=True,
        **({"research_cue_control": research_cue_control} if research_cue_control is not None else {}),
        **({"research_trace_ancestry": True} if research_shadow else {}),
        **({"research_shared_control": research_shared_control} if research_shared_control is not None else {}))
    row: dict[str, Any] = {
        "position": int(position),
        "gold_token_id": target,
        "pretarget_state_id": state_id,
        "snapshot_restored": True,
        "torch_rng_restored": True,
        "candidate_count": int(len(token_ids)),
        "mesh_context": dict(getattr(core, "_last_mesh_context", {}) or {}),
    }
    if research_shadow:
        from ziwago.research.native import observed_ancestry, shadow_sll_frontier
        row["research_shadow"] = {"ancestry": observed_ancestry(row["mesh_context"])}
        if token_ids and logits.numel():
            row["research_shadow"]["sll_frontier"] = shadow_sll_frontier(
                core.spiking_language_loop, token_ids, logits, snapshot_id=state_id)
        else:
            row["research_shadow"]["sll_frontier"] = {"status": "score_unavailable", "execution_permitted": False}
    if research_shared_control is not None:
        row["mesh_eventful"] = bool(core.spiking_language_loop.last_spike_nonzero)
        row["target_worst_rank"] = None
        row["score_finite"] = bool(torch.isfinite(logits).all())
    if not token_ids or not logits.numel() or target not in token_ids:
        row.update({"target_rank": None, "target_nll": None,
                    "candidate_miss": True})
        return row
    target_col = token_ids.index(target)
    target_score = logits[target_col]
    if research_shared_control is not None:
        if not row["score_finite"]:
            row.update(target_rank=None,target_nll=None,candidate_miss=False)
            return row
        row["target_worst_rank"] = int((logits >= target_score).sum().item())
    row.update({
        "target_rank": int((logits > target_score).sum().item()) + 1,
        "target_nll": float(-logits.log_softmax(0)[target_col]),
        "winner_token_id": int(token_ids[int(logits.argmax().item())]),
        "candidate_miss": False,
        "spike_count": float(out.spike_count_window.sum()),
    })
    return row


def _sample_positions(length: int) -> list[int]:
    return sorted({0, min(1, length - 1), max(0, length - 2)})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-line", type=int, default=3)
    parser.add_argument(
        "--group-map",
        default=",".join(f"{line}={group}" for line, group in DEFAULT_GROUP_MAP.items()))
    parser.add_argument("--fit-groups", default=",".join(DEFAULT_FIT_GROUPS))
    parser.add_argument("--evaluation-groups", default=",".join(DEFAULT_EVAL_GROUPS))
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--research-shadow", action="store_true",
                        help="Measure ancestry and exact-frontier diagnostics; no runtime changes")
    parser.add_argument("--research-cue-controls", action="store_true",
                        help="Add separate matched-state sham, duplicate, rotated cue arms (costly)")
    parser.add_argument("--research-shared-controls", action="store_true",
                        help="Measure the fixed six-arm pre-Mesh shared-origin calibration grid")
    args = parser.parse_args()

    group_map = _parse_group_map(args.group_map)
    fit_groups = _csv_set(args.fit_groups)
    evaluation_groups = _csv_set(args.evaluation_groups)
    if fit_groups & evaluation_groups or fit_groups | evaluation_groups != set(group_map.values()):
        raise ValueError("Every family must belong to exactly one disjoint split")
    if args.train_line in group_map:
        raise ValueError("The training pair cannot also be a held-out family")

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
        raise RuntimeError("Stepwise reliability probe must start without a checkpoint")

    selected = _load_selected_pairs(core, set(group_map) | {args.train_line})
    train_item = selected[args.train_line]
    heldout_items = {family: selected[line]
                     for line, family in group_map.items()}
    core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw))
    train_pair = TokenizedDialogPair(
        source_dataset="dolly15k_mesh_reliability_stepwise_microtrain",
        stimulus_ids=list(train_item["prompt_ids"]),
        response_ids=list(train_item["response_ids"]),
        quality_reward_hint=1.0, split="train")
    training = core.train_wave_with_neuromodulator_reward(
        [train_pair], wave_idx=1,
        training_modules=["spiking", "dendritic", "hippocampus"])

    paired_rows: list[dict[str, Any]] = []
    shared_cue_cases = []
    family_reports: dict[str, Any] = {}
    branch_restore_count = 0
    with core.evaluation_context():
        organism_start = core.export_runtime_state(reuse_tensors=True)
        for family, item in heldout_items.items():
            core.load_runtime_state(organism_start, remove_missing_attributes=True)
            q_raw = core.compute_stimulus_vec64(item["prompt_ids"])
            q_vec, _, _ = core._prepare_language_query(
                item["prompt"], q_raw, use_ngrams=False)
            family_start = core.export_runtime_state(reuse_tensors=True)
            family_rows = []
            for position in _sample_positions(len(item["response_ids"])):
                core.load_runtime_state(family_start, remove_missing_attributes=True)
                # Construct one shared gold-prefix state with all context
                # sources active; every branch below starts from its snapshot.
                for prefix_pos in range(position):
                    core._language_token_distribution(
                        q_vec, item["response_ids"][:prefix_pos], prefix_pos,
                        use_tdr=True, ablation={})
                target_snapshot = core.export_runtime_state(reuse_tensors=True)
                state_id = hashlib.sha256(
                    (f"{args.seed}:{family}:{item['sha256']}:{position}:"
                     f"{item['response_ids'][:position]}").encode("utf-8")
                ).hexdigest()
                all_on = _score_branch(
                    core, item, q_vec, position, target_snapshot, state_id,
                    use_tdr=True, ablation={}, research_shadow=args.research_shadow)
                branch_restore_count += 1
                branch_rows = {source: {"on": [all_on], "off": []}
                               for source in OFF_BRANCHES}
                for source, condition in OFF_BRANCHES.items():
                    off = _score_branch(
                        core, item, q_vec, position, target_snapshot, state_id,
                        use_tdr=condition["use_tdr"],
                        ablation=condition["ablation"], research_shadow=args.research_shadow)
                    branch_restore_count += 1
                    branch_rows[source]["off"].append(off)
                control_rows = {}
                if args.research_cue_controls:
                    for source in OFF_BRANCHES:
                        for arm in ("sham", "duplicate", "rotate"):
                            control_rows[f"{source}:{arm}"] = _score_branch(
                                core, item, q_vec, position, target_snapshot, state_id,
                                use_tdr=True, ablation={}, research_shadow=args.research_shadow,
                                research_cue_control=(source, arm))
                            branch_restore_count += 1
                    control_rows["tdr_pool_c:off"] = _score_branch(
                        core, item, q_vec, position, target_snapshot, state_id,
                        use_tdr=True, ablation={"tdr_pool_c": True}, research_shadow=args.research_shadow)
                    branch_restore_count += 1
                shared_rows = {}
                if args.research_shared_controls:
                    from dataclasses import asdict
                    from ziwago.research.shared_probe import capture_native_shared_case
                    shared_case, shared_rows = capture_native_shared_case(
                        core, q_vec, item["response_ids"][:position], position,
                        int(item["response_ids"][position]),
                        case_id=f"{args.seed}:{family}:{position}", family_id=family,
                        split="calibration" if family in fit_groups else "heldout",
                        state_snapshot=target_snapshot)
                    shared_cue_cases.append(asdict(shared_case))
                    branch_restore_count += len(shared_rows)
                pairs = build_target_step_source_pairs(
                    branch_rows, prompt_group_id=family,
                    group_identity="semantic_family")
                paired_rows.extend(pairs)
                family_rows.append({
                    "position": position,
                    "gold_token_id": int(item["response_ids"][position]),
                    "pretarget_state_id": state_id,
                    "shared_prefix_policy": "all_context_sources_teacher_forced_gold_prefix",
                    "all_source_rank": all_on.get("target_rank"),
                    "all_source_nll": all_on.get("target_nll"),
                    "candidate_miss": bool(all_on.get("candidate_miss")),
                    **({"research_shadow": {"all_sources": all_on.get("research_shadow"),
                        "ablations": {source: branch["off"][0].get("research_shadow")
                                      for source, branch in branch_rows.items()}}}
                       if args.research_shadow else {}),
                    **({"research_cue_controls": control_rows} if args.research_cue_controls else {}),
                    **({"research_shared_controls": shared_rows} if args.research_shared_controls else {}),
                    "source_effects": {
                        row["source"]: {
                            "delta_nll_off_minus_on": row["outcome"]["delta_nll_off_minus_on"],
                            "delta_rank_off_minus_on": row["outcome"]["delta_rank_off_minus_on"],
                            "cue_available": row["features"]["cue_available"],
                        }
                        for row in pairs
                    },
                })
            family_reports[family] = {
                "line_1based": int(item["line"]),
                "category": str(item["row"].get("category") or "unknown"),
                "pair_sha256": item["sha256"],
                "prompt_bpe": len(item["prompt_ids"]),
                "response_bpe": len(item["response_ids"]),
                "sampled_positions": family_rows,
            }

    readiness = assess_source_reliability_fit(
        paired_rows, fit_groups=fit_groups, evaluation_groups=evaluation_groups)
    report = {
        "schema": "ziwago.mesh_source_reliability_stepwise.v1",
        "purpose": "single-target-step marginal effects on a shared all-source gold-prefix state",
        "checkpoint_loaded": False,
        "seed": int(args.seed),
        "training_pair": {
            "line_1based": int(train_item["line"]),
            "sha256": train_item["sha256"],
            "prompt_bpe": len(train_item["prompt_ids"]),
            "response_bpe": len(train_item["response_ids"]),
        },
        "intervention_scope": "single_target_step_given_shared_prefix",
        "state_control": (
            "For each position, all-source gold-prefix rollout creates one runtime "
            "snapshot; that exact snapshot and RNG are restored before all-source "
            "and each all-source-minus-one-source branch."
        ),
        "shared_prefix_policy": "all_context_sources_teacher_forced_gold_prefix",
        "family_split": {
            "fit_groups": sorted(fit_groups),
            "evaluation_groups": sorted(evaluation_groups),
            "unit": "semantic_prompt_family",
        },
        "heldout_families": family_reports,
        "source_reliability_pairs": paired_rows,
        **({"shared_cue_schema": "ziwago.research.shared_cue_cases.v1",
            "shared_cue_cases": shared_cue_cases} if args.research_shared_controls else {}),
        "readiness": readiness,
        "branch_restore_count": branch_restore_count,
        "behavior_changed_by_reliability_gate": False,
        "decoder_logits_changed": False,
        **({"research_cue_controls": "evaluation-only native input interventions; no gate or post-Mesh logits",
            "control_count_per_target": len(OFF_BRANCHES)*3+1} if args.research_cue_controls else {}),
        "training_summary": {key: value for key, value in training.items()
                             if key != "organism"},
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "elapsed_seconds": report["elapsed_seconds"],
        "pairs": len(paired_rows),
        "families": len(family_reports),
        "branches_restored": branch_restore_count,
        "fit_ready": readiness["fit_ready"],
        "reasons": readiness["reasons"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
