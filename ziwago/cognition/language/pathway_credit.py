"""Legacy on-policy credit assignment for pre-mesh token evidence pathways."""
from __future__ import annotations

import torch


PATHS = ("readout", "spiking", "pc", "episodic")
POLICY_FEATURES = ("ach", "ne", "da", "ht")
POLICY_PATHS = PATHS[:3]  # Episodic evidence has a separate log-scale calibration.
POLICY_LOG_GAIN_GATE = 0.35
EVIDENCE_LOG_SCALE_LIMIT = 0.7


def response_reward(emitted, reference, ended):
    """Signed edit similarity; EOS adds credit only in proportion to content match.

    The EOS increment is 0.5 * similarity, so an empty/unmatched response gets
    no closure bonus. Exact content plus EOS scores +1; content without EOS
    receives the smaller 0.75-weighted score.
    """
    row = list(range(len(reference) + 1))
    for i, token in enumerate(emitted, 1):
        new = [i]
        for j, target in enumerate(reference, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (token != target)))
        row = new
    similarity = 1.0 - row[-1] / max(1, len(emitted), len(reference))
    content_reward = 1.5 * similarity - 1.0
    eos_bonus = 0.5 * similarity * bool(ended)
    return content_reward + eos_bonus


@torch.no_grad()
def learn_response_credit(core, prompt, reference, *, seed, budget=16):
    """Archived additive-path credit rule; the unified mesh has no such paths.

    This entry point returns an explicit status for the single-decoder architecture
    instead of silently mutating policy weights that no longer affect generation.
    """
    decoder = getattr(core, "spiking_language_loop", None)
    architecture_id = str(getattr(decoder, "architecture_id", ""))
    if architecture_id.startswith("mesh-contextual"):
        return {"status": "retired_single_mesh_decoder", "budget": int(budget),
                "weights_updated": False}
    reference = list(reference)
    if not reference or len(reference) + 1 > budget:
        return {"status": "reference_outside_budget", "budget": budget}
    if (not core.learning_enabled or not core.chemistry.is_awake
            or not core.neuromodulation_enabled or not core.chemistry_actuation_enabled
            or not core.chemistry_path_policy_enabled):
        return {"status": "learning_gate_closed", "budget": budget}
    gen = torch.Generator().manual_seed(seed)
    eligibility = torch.zeros(len(POLICY_FEATURES), len(POLICY_PATHS))
    calibration = torch.zeros(len(PATHS))
    prefix = []
    ended = False
    matched_steps = sampled_steps = 0
    target_nll = 0.0
    weights = core.chemistry_path_policy_weights.detach().cpu().clone()
    prior = core.evidence_log_scales.detach().cpu().clone()
    if tuple(weights.shape) != eligibility.shape:
        raise ValueError(
            "chemistry_path_policy_weights must have axes "
            f"[chemistry_features={len(POLICY_FEATURES)}, policy_paths={len(POLICY_PATHS)}], "
            f"got {tuple(weights.shape)}"
        )
    if prior.numel() != len(PATHS):
        raise ValueError(f"evidence_log_scales must contain {len(PATHS)} pathway values")
    targets = reference + [core.eos_token_id]
    observer_calls = 0
    with core.evaluation_context():
        q_raw = core.compute_stimulus_vec64(core.encode_text(prompt))
        q, _, _ = core._prepare_language_query(prompt, q_raw, fast=True)

        def observe(ids, logits, components, actuation):
            nonlocal selected, matched_steps, sampled_steps, target_nll, observer_calls
            observer_calls += 1
            if observer_calls > 1:
                raise RuntimeError("credit_observer must be called once per decoder step")
            if logits.ndim != 1 or logits.numel() != len(ids):
                raise ValueError("credit_observer logits must align with candidate IDs")
            probs = logits.detach().float().cpu().softmax(0)
            choice = int(torch.multinomial(probs, 1, generator=gen))
            selected = ids[choice]
            path_scores = []
            for name in PATHS:
                value = components.get(name)
                if not isinstance(value, torch.Tensor) or value.shape != logits.shape:
                    raise ValueError(f"credit component {name!r} must align with candidate logits")
                path_scores.append(value.detach().float().cpu())
            paths = torch.stack(path_scores)
            expectation = paths @ probs
            features = torch.as_tensor(
                actuation.get("chemistry_path_policy_features"), dtype=torch.float32)
            if features.shape != (len(POLICY_FEATURES),):
                raise ValueError(
                    "chemistry_path_policy_features must be ordered "
                    f"{POLICY_FEATURES}, got shape {tuple(features.shape)}"
                )
            # Weights are [chemistry feature, controlled path], matching
            # flat._chemistry_path_policy_gains().
            log_gains = features @ (weights - weights.mean(1, keepdim=True))
            score = (paths[:len(POLICY_PATHS), choice]
                     - expectation[:len(POLICY_PATHS)])
            score = score * (log_gains.abs() < POLICY_LOG_GAIN_GATE)
            eligibility.add_(features[:, None] * (score - score.mean()))
            sampled_steps += 1
            if prefix == reference[:len(prefix)] and len(prefix) < len(targets):
                target = targets[len(prefix)]
                if target in ids:
                    col = ids.index(target)
                    direction = ((paths[:, col] - expectation)
                                 * ((prior - prior.mean()).abs() < EVIDENCE_LOG_SCALE_LIMIT))
                    calibration.add_(direction - direction.mean())
                    target_nll -= float(probs[col].clamp_min(1e-12).log())
                    matched_steps += 1

        for pos in range(budget):
            selected = None
            observer_calls = 0
            core._language_token_distribution(q, prefix, pos, credit_observer=observe)
            if selected is None or core._language_abstain_requested:
                break
            if selected == core.eos_token_id:
                ended = True
                break
            prefix.append(selected)

    reward = response_reward(prefix, reference, ended)
    # Sequence log-probability is a sum. Clip the complete trajectory update once.
    policy_delta = eligibility * reward
    policy_delta.mul_(0.001 / max(1.0, float(policy_delta.norm())))
    calib_delta = calibration / max(1, matched_steps)
    calib_delta.mul_(0.001 / max(1.0, float(calib_delta.norm())))
    core.chemistry_path_policy_weights.add_(policy_delta.to(core.chemistry_path_policy_weights))
    core.evidence_log_scales.add_(calib_delta.to(core.evidence_log_scales))
    return {"status": "sampled" if sampled_steps else "empty_shortlist",
            "seed": seed, "budget": budget, "steps": sampled_steps, "eos": ended,
            "reference_ids": reference, "emitted_ids": prefix, "response_reward": reward,
            "eligibility_norm": float(eligibility.norm()), "policy_update_norm": float(policy_delta.norm()),
            "calibration_targets": matched_steps, "target_nll_sum": target_nll,
            "calibration_update_norm": float(calib_delta.norm())}
