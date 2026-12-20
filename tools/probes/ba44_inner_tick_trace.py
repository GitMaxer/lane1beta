#!/usr/bin/env python3
"""Capture per-column electrical state for each inner BA44 presentation tick.

This is a read-only diagnostic: it loads a v20 checkpoint, presents one fixed
query/prefix through the production language-component path, and emits a JSON
trace. It does not update task weights or save organism state.
"""
from __future__ import annotations

import argparse
import hashlib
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

from ziwago_assistant import ZiwagoBiologicalSNNAssistant


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stats(value) -> dict[str, float]:
    tensor = torch.as_tensor(value).detach().float()
    if not tensor.numel():
        return {"mean": 0.0, "min": 0.0, "max": 0.0, "norm": 0.0}
    return {
        "mean": float(tensor.mean()),
        "min": float(tensor.min()),
        "max": float(tensor.max()),
        "norm": float(tensor.norm()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--query", default="What do the company's stated goals include?")
    parser.add_argument("--prefix", default="The company who's stated goals")
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--free-run-steps", type=int, default=0,
                        help="Measure the raw autoregressive decoder with TDR on and chemical actuation on/off.")
    parser.add_argument("--credit-train", type=Path,
                        help="Measure one outcome update on the shortest admissible response in this training JSONL.")
    parser.add_argument("--freeze-router-homeostasis", action="store_true",
                        help="Diagnostic ablation: restore expert thresholds after each inference tick.")
    parser.add_argument("--no-chemistry-actuation", action="store_true",
                        help="Diagnostic A/B: disable chemistry delivery to cortical pathways.")
    parser.add_argument("--lock-experts-within-presentation", action="store_true",
                        help="Diagnostic ablation: reuse tick 0's top-k experts for the remaining dwell ticks.")
    parser.add_argument("--sleep-before-probe", action="store_true",
                        help="Run one requested full sleep cycle before the electrical trace.")
    parser.add_argument("--neutralize-release-nmda", action="store_true",
                        help="Diagnostic A/B: use physiology P_release and NMDA gain 1.0, leaving zonal Ado active.")
    parser.add_argument("--zero-zonal-ado", action="store_true",
                        help="Diagnostic A/B: zero only the cortical zonal adenosine input.")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {checkpoint}")

    torch.set_num_threads(4)
    checkpoint_sha = _sha256(checkpoint)
    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=checkpoint, workers=1, cpu_threads=4,
        seed=args.seed, expected_checkpoint_sha256=checkpoint_sha,
        runtime_version=20,
    )
    core = assistant.organism
    if args.free_run_steps > 0:
        rows = []
        ablations = (
            ("chemistry_full", True, False, False, None, 1.0),
            ("zone_ado_75pct", True, False, False, None, 0.75),
            ("zone_ado_50pct", True, False, False, None, 0.50),
            ("release_nmda_neutralized", True, True, False, None, 1.0),
            ("a1_presynaptic_neutralized", True, False, False, "a1", 1.0),
            ("ado_postsynaptic_neutralized", True, False, False, "postsynaptic", 1.0),
            ("zonal_ado_zeroed", True, False, True, None, 0.0),
            ("chemistry_off", False, False, False, None, 1.0),
        )
        for mode, enabled, neutralize_release_nmda, zero_zonal_ado, ado_path, ado_scale in ablations:
            with core.evaluation_context():
                core.chemistry_actuation_enabled = enabled
                core.tdr_enabled = True
                original_moe_step = core.moe_cortex.step
                original_column_steps = []

                if ado_path is not None:
                    for column in core.moe_cortex.columns:
                        original_column_step = column.step

                        def ablated_column_step(*column_args, _column=column,
                                                _original=original_column_step,
                                                **column_kwargs):
                            if ado_path == "a1":
                                context = getattr(_column, "_mod_ctx", {})
                                if isinstance(context, dict) and "clock_tick" in context:
                                    _column._mod_ctx = dict(context, a1_gain=1.0)
                            elif ado_path == "postsynaptic":
                                _column.pyr.ado_i.zero_()
                            return _original(*column_args, **column_kwargs)

                        original_column_steps.append((column, original_column_step))
                        column.step = ablated_column_step

                def ablated_moe_step(*step_args, **step_kwargs):
                    context = step_kwargs.get("organism_context")
                    if isinstance(context, dict) and (
                            neutralize_release_nmda or zero_zonal_ado or ado_scale != 1.0):
                        context = dict(context)
                        if neutralize_release_nmda:
                            context["p_release"] = float(core.chemistry.p_release())
                            context["nmda_gain"] = 1.0
                        if zero_zonal_ado:
                            context["zone_ado"] = torch.zeros_like(context["zone_ado"])
                        elif ado_scale != 1.0:
                            context["zone_ado"] = context["zone_ado"] * float(ado_scale)
                        step_kwargs["organism_context"] = context
                    return original_moe_step(*step_args, **step_kwargs)

                try:
                    core.moe_cortex.step = ablated_moe_step
                    q_raw = core.compute_stimulus_vec64(core.encode_text(args.query))
                    q, _, _ = core._prepare_language_query(args.query, q_raw, fast=True)
                    prefix = []
                    steps = []
                    for pos in range(args.free_run_steps):
                        ids, logits, _, _ = core._language_token_distribution(q, prefix, pos)
                        step = dict(core.last_chemistry_actuation["evidence_ledger"])
                        for key in ("winner_before_eos", "winner_after_eos"):
                            token_id = step.get(key)
                            step[f"{key}_piece"] = (
                                core.decode_token(int(token_id))
                                if token_id is not None else None)
                        chem = core.chemistry
                        step["organism_chemistry"] = {
                            "phase": str(chem.phase),
                            "awake": bool(chem.is_awake),
                            "sleep_pressure": float(chem.process_s),
                            "tick": int(chem.tick),
                        }
                        if getattr(core, "life", None) is not None:
                            step["organism_last_tick"] = {
                                key: value for key, value in core.life.last_tick.items()
                                if key in ("load", "spikes", "phase", "tick", "time_ms",
                                           "chemistry_actuation_enabled")
                            }
                        steps.append(step)
                        if not ids or core._language_abstain_requested:
                            break
                        token = ids[int(logits.argmax())]
                        step["piece"] = core.decode_token(token)
                        if token == core.eos_token_id:
                            break
                        prefix.append(token)
                    rows.append({"mode": mode, "chemistry": enabled,
                                 "neutralize_release_nmda": neutralize_release_nmda,
                                 "zero_zonal_ado": zero_zonal_ado,
                                 "zone_ado_scale": ado_scale,
                                 "steps": steps, "text": core.decode_tokens(prefix)})
                finally:
                    core.moe_cortex.step = original_moe_step
                    for column, original_column_step in original_column_steps:
                        column.step = original_column_step
        credit = None
        if args.credit_train:
            from ziwago.cognition.language.pathway_credit import learn_response_credit
            samples = [json.loads(line) for line in args.credit_train.read_text(encoding="utf-8").splitlines() if line.strip()]
            if any(row.get("split") != "train" for row in samples):
                raise ValueError("Outcome probe requires an explicitly labeled training split")
            options = [(core.encode_text(row["response"]), row) for row in samples]
            reference, row = min(((ids, row) for ids, row in options
                                  if 2 <= len(ids) < core.dendritic_plateau_readout.max_pos),
                                 key=lambda entry: len(entry[0]))
            credit = learn_response_credit(core, row["prompt"], reference, seed=args.seed, budget=len(reference) + 1)
            credit.update(family=row["family_id"], training_sha256=_sha256(args.credit_train))
        print(json.dumps({"query": args.query, "checkpoint_sha256": checkpoint_sha,
                          "projector_local_credit_calls": core.spiking_language_loop.total_updates,
                          "projector_last_features_norm": float(
                              core.spiking_language_loop.last_features.detach().float().norm()),
                          "seed": args.seed, "runs": rows, "training_credit": credit}, ensure_ascii=True))
        return 0
    sleep_report = (assistant.genesis.sleep_cycle(wave_idx=0, requested=True)
                    if args.sleep_before_probe else None)
    core.ba44_syntax_enabled = True
    core.tdr_enabled = False
    core.chemistry_actuation_enabled = not args.no_chemistry_actuation

    prefix_ids = core.encode_text(args.prefix)
    query_ids = core.encode_text(args.query)
    query_vec = core.compute_stimulus_vec64(query_ids)
    candidate_ids = list(dict.fromkeys(
        prefix_ids + core.encode_text(" include he then who") + [core.eos_token_id]
    ))
    readout = core.dendritic_plateau_readout
    for token_id in candidate_ids:
        readout._ensure_token_col(token_id)
    core.spiking_language_loop.ensure_tokens(candidate_ids)
    candidate_cols = [readout.tok_to_col[token_id] for token_id in candidate_ids]

    tick_headers: list[dict[str, object]] = []
    column_trace: list[dict[str, object]] = []
    current_tick = {"index": -1}
    first_cortical_input = {"value": None}
    original_moe_step = core.moe_cortex.step
    original_route = core.moe_cortex.route_top_k_columns
    locked_route: dict[str, object] = {"ids": None, "weights": None}

    def tracked_route(*route_args, **route_kwargs):
        if args.lock_experts_within_presentation and locked_route["ids"] is not None:
            weights = locked_route["weights"]
            return list(locked_route["ids"]), weights.clone()
        ids, weights = original_route(*route_args, **route_kwargs)
        if args.lock_experts_within_presentation:
            locked_route["ids"] = list(ids)
            locked_route["weights"] = weights.detach().clone()
        return ids, weights

    core.moe_cortex.route_top_k_columns = tracked_route

    def tracked_moe_step(*step_args, **step_kwargs):
        current_tick["index"] = len(tick_headers)
        context = step_kwargs.get("organism_context")
        if isinstance(context, dict) and (args.neutralize_release_nmda or args.zero_zonal_ado):
            context = dict(context)
            if args.neutralize_release_nmda:
                context["p_release"] = float(core.chemistry.p_release())
                context["nmda_gain"] = 1.0
            if args.zero_zonal_ado:
                context["zone_ado"] = torch.zeros_like(context["zone_ado"])
            step_kwargs["organism_context"] = context
        x_in = step_kwargs.get("x_in", step_args[0] if step_args else None)
        x_flat = torch.as_tensor(x_in).detach().float().flatten()
        x_norm = float(x_flat.norm())
        if first_cortical_input["value"] is None:
            first_cortical_input["value"] = x_flat.clone()
        first = first_cortical_input["value"]
        input_cosine = float(torch.nn.functional.cosine_similarity(
            x_flat, first.to(x_flat), dim=0)) if x_flat.numel() else 0.0
        homeostasis_before = core.moe_cortex.homeostatic_expert_theta.detach().float().clone()
        if x_flat.numel() == core.moe_cortex.w_router.shape[1]:
            base_router = core.moe_cortex.w_router.to(x_flat.device) @ x_flat
            base_router = base_router - homeostasis_before.to(x_flat.device)
            router_top = torch.topk(base_router, min(3, base_router.numel())).values
            base_top_gap = (float(router_top[0] - router_top[1])
                            if router_top.numel() > 1 else 0.0)
        else:
            base_top_gap = None
        out = original_moe_step(*step_args, **step_kwargs)
        if args.freeze_router_homeostasis:
            core.moe_cortex.homeostatic_expert_theta.copy_(homeostasis_before)
        organism_context = step_kwargs.get("organism_context") or {}
        xchem = getattr(core.life, "xchem", None)
        xchem_release_scale = (float(xchem.p_release_scale()) if xchem is not None else 1.0)
        tick_headers.append({
            "tick": current_tick["index"],
            "cortical_input_norm": x_norm,
            "cortical_input_cosine_to_tick0": input_cosine,
            "base_router_top1_top2_gap": base_top_gap,
            "active_expert_ids": [int(cid) for cid in out.active_expert_ids],
            "spikes_nonzero": int(torch.count_nonzero(out.combined_spikes)),
            "spikes_sum": float(out.combined_spikes.detach().float().sum()),
            "l5_norm": float(out.combined_l5_drive.detach().float().norm()),
            "gating_max": float(out.gating_weights.detach().float().max()),
            "p_release": float(organism_context.get("p_release", 1.0)),
            "physiology_p_release": float(core.chemistry.p_release()),
            "extended_chemistry_p_release_scale": xchem_release_scale,
            "extended_chemistry_nmda_gain": (float(xchem.nmda_gain()) if xchem is not None else 1.0),
            "ach": float(organism_context.get("ach", 0.0)),
            "ado_mean": float(torch.as_tensor(organism_context.get(
                "zone_ado", torch.zeros(1))).detach().float().mean()),
            "homeostasis_delta_norm": float((
                core.moe_cortex.homeostatic_expert_theta.detach().float()
                - homeostasis_before).norm()),
        })
        return out

    core.moe_cortex.step = tracked_moe_step
    originals = []
    for column_id, column in enumerate(core.moe_cortex.columns):
        pool = column.pyr
        original_step = pool.step
        originals.append((pool, original_step))

        def make_pool_hook(cid, column_name, owner, step_fn):
            def traced_pool_step(g_ampa, g_nmda, g_gaba, *step_args, **step_kwargs):
                v_s_before = owner.v_s.detach().float().clone()
                theta_before = owner.theta.detach().float().clone()
                ado_before = owner.ado_i.detach().float().clone()
                energy_before = owner.energy.detach().float().clone()
                out = step_fn(g_ampa, g_nmda, g_gaba, *step_args, **step_kwargs)

                ach = float(step_kwargs.get("ach", 0.0))
                vth_shift = float(step_kwargs.get("vth_shift", 0.0))
                histamine = float(step_kwargs.get("histamine", 0.0))
                apical_plateau = 4.0 * torch.tanh(
                    (out.v_a.detach().float() - (-60.0)).clamp(min=0.0) / 15.0
                )
                theta_eff = (
                    theta_before - vth_shift - 1.5 * ach - apical_plateau
                    + owner.cfg.ado_theta_gain * ado_before
                    - owner.cfg.hist_theta_gain * histamine
                )
                g_met = float(getattr(owner, "met_gain", 1.0)) * (
                    owner.cfg.k_atp * (1.0 - energy_before).square()
                    + owner.cfg.k_girk * ado_before
                )
                p_rel = float(step_kwargs.get("p_rel", 1.0))
                column_trace.append({
                    "tick": current_tick["index"],
                    "column": cid,
                    "column_name": column_name,
                    "g_ampa": _stats(g_ampa),
                    "g_ampa_after_release": _stats(g_ampa * p_rel),
                    "g_nmda": _stats(g_nmda),
                    "g_gaba": _stats(g_gaba),
                    "v_s_before": _stats(v_s_before),
                    "v_s_after": _stats(out.v_s),
                    "v_d_after": _stats(out.v_d),
                    "theta_before": _stats(theta_before),
                    "effective_theta": _stats(theta_eff),
                    "g_met_before": _stats(g_met),
                    "p_release": p_rel,
                    "vth_shift": vth_shift,
                    "v_a_after": _stats(out.v_a),
                    "ach": ach,
                    "histamine": histamine,
                    "spikes_nonzero": int(torch.count_nonzero(out.s)),
                    "spikes_sum": float(out.s.detach().float().sum()),
                })
                return out
            return traced_pool_step

        pool.step = make_pool_hook(column_id, column.name, pool, original_step)

    try:
        components, cortical_out, l5, candidates = core._language_token_components(
            query_vec, prefix_ids, len(prefix_ids), candidate_cols=candidate_cols,
            full_cortical_context=True, cortical_learning=False,
        )
    finally:
        core.moe_cortex.step = original_moe_step
        core.moe_cortex.route_top_k_columns = original_route
        for pool, original_step in originals:
            pool.step = original_step

    print(json.dumps({
        "stage": "complete",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "query": args.query,
        "prefix": args.prefix,
        "prefix_decoded": core.decode_tokens(prefix_ids),
        "router_homeostasis_frozen": bool(args.freeze_router_homeostasis),
        "chemistry_actuation_enabled": bool(core.chemistry_actuation_enabled),
        "experts_locked_within_presentation": bool(args.lock_experts_within_presentation),
        "sleep_before_probe": sleep_report,
        "neutralize_release_nmda": bool(args.neutralize_release_nmda),
        "zero_zonal_ado": bool(args.zero_zonal_ado),
        "extended_chemistry": core.life._volume_telemetry(),
        "candidate_count": len(candidate_ids),
        "syntax_state": dict(getattr(core, "_last_ba44_syntax_state", {}) or {}),
        "tick_count": len(tick_headers),
        "ticks": tick_headers,
        "column_trace": column_trace,
        "aggregate": {
            "spikes_nonzero": int(torch.count_nonzero(cortical_out.combined_spikes)),
            "spikes_sum": float(cortical_out.combined_spikes.detach().float().sum()),
            "l5_norm": float(l5.detach().float().norm()),
            "spiking_features_norm": float(core.spiking_language_loop.last_features.detach().float().norm()),
            "component_logit_norms": {
                name: float(value.detach().float().norm())
                for name, value in components.items()
            },
            "candidate_count_after_scoring": len(candidates),
        },
    }, ensure_ascii=False, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
