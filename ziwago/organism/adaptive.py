"""Experimental local rules for IntegratedOrganism. No language readout access.

A credit address is the last physical tick of a scored presentation in
*this* runtime. Its lifetime is bounded by the ordinary cortical replay queue.
"""
from __future__ import annotations

import math

import torch


def route_adjustment(life, chem, enabled, locked):
    """Price a fixed number of MoE slots, without overriding forced routes."""
    if not enabled or locked or not chem.is_awake:
        reason = "ablation" if not enabled else "locked" if locked else "sleep"
        return None, {"status": reason}
    atp = chem.zone_atp
    release = atp / (1.0 + (chem.zone_ado.to(atp) / 0.35).square())
    previous = getattr(life, "_last_mesh_yield", None)
    utility = torch.zeros_like(atp)
    if previous is not None and previous["tick"] == chem.tick - 1:
        utility = previous["value"].to(atp)
        if (utility.shape != atp.shape or not torch.isfinite(utility).all()
                or not ((utility >= 0) & (utility <= 1)).all()):
            raise ValueError("invalid previous mesh yield")
    # Keep the existing top-k budget and the independent local ATP gate.
    # No bonus for recruitment under the plasticity energy floor.
    bonus = torch.where(atp > chem.cfg.theta_energy, utility, 0.0)
    bias = (0.15 * (release * (1.0 + bonus) - 1.0)).clamp(-0.15, 0.15)
    return bias, {"status": "applied", "bias": bias.tolist()}


@torch.no_grad()
def remember_mesh_yield(life, out, chem, load, report):
    """Use actual final source, never pre-competition winners or labels."""
    if not chem.is_awake or report["status"] == "ablation":
        vars(life).pop("_last_mesh_yield", None)
        return
    frame, = out.zone_event_frames
    source = frame.mesh_final_source
    if (frame.tick_id != chem.tick or not isinstance(source, torch.Tensor)
            or source.shape != (1, life.n_neurons) or source.dtype != torch.long):
        raise ValueError("missing final mesh source evidence")
    zones = torch.arange(life.n_zones, device=source.device)
    # -2 (recurrence) and -1 (silence) earn no credit. Use fixed resolution
    # as denominator so a single survivor cannot claim an entire population.
    hits = (source == zones[:, None]).sum(1).to(chem.zone_atp)
    cost = torch.as_tensor(load, device=hits.device, dtype=hits.dtype)
    value = hits / life.n_neurons / (1.0 + cost)
    life._last_mesh_yield = {"tick": int(chem.tick), "value": value}
    report["final_sites"] = hits.long().tolist()


@torch.no_grad()
def capture_exposure(life, core, frames, receipt):
    """Called after native admission, before publishing any queue changes."""
    life.cfg.validate_controls()
    chem = core.chemistry
    if (core.life is not life or not frames or type(chem.tick) is not int
            or frames[-1].tick_id != chem.tick or not math.isfinite(chem.time_ms)):
        raise ValueError("adaptive credit requires the current physical frame")
    if any(item.get("exposure", {}).get("tick") == chem.tick for item in life.replay):
        raise ValueError("duplicate adaptive credit for physical tick")
    role = life.cfg.role_contrast_enabled and receipt.get("role_scope", True) is True
    zones, missing = {}, 0
    for offset, frame in enumerate(frames):
        gains = frame.local_plasticity
        if not isinstance(gains, tuple) or len(gains) != life.n_zones:
            raise ValueError("missing physical plasticity receipt")
        for cid in frame.active_zone_ids:
            gain = gains[cid]
            if type(gain) is not float or not math.isfinite(gain) or gain < 0:
                raise ValueError("invalid exposure plasticity")
            if gain == 0 or not life.training_active:
                continue
            zone = zones.setdefault(cid, {"gains": {}, "drives": {}})
            zone["gains"][offset] = min(1.0, gain)
            if role:
                col = core.moe_cortex.columns[cid]
                slot = col._apical_credit_slot(frame.tick_id)
                evidence = None if slot is None else col._apical_branch_evidence(slot)
                if evidence is None:
                    # An extended recovery dwell can exceed the local ring.
                    # Never substitute the live cache for an expired sample.
                    missing += 1
                    continue
                drive, = evidence[0].detach().unbind(0)
                if torch.equal(drive, drive[:1].expand_as(drive)):
                    drive = drive[:1]
                zone["drives"][offset] = drive.clone()
    return dict(tick=chem.tick, time_ms=float(chem.time_ms), frame_count=len(frames),
                zones=zones, missing_branches=missing,
                reward_open=bool(zones and life.cfg.delayed_reward_enabled
                                 and getattr(core, "chemistry_actuation_enabled", True)),
                pair_open=bool(role and any(z["drives"] for z in zones.values())))


def _lookup(life, core, tick, kind):
    life._assert_tick_consistent(kind)
    life.cfg.validate_controls()
    if (core.life is not life or life._tick_mutating or not core.chemistry.is_awake
            or getattr(core, "_evaluation_depth", 0)
            or core.learning_enabled is not True or life.learning_enabled is not True):
        raise ValueError("adaptive learning requires its awake learning owner")
    if (type(tick) is not int or not 0 < tick <= core.chemistry.tick
            or core.moe_cortex.global_clock_tick != core.chemistry.tick):
        raise ValueError("invalid physical tick address")
    matches = [item for item in life.replay if item.get("exposure", {}).get("tick") == tick]
    if len(matches) != 1:
        raise ValueError("expired or ambiguous exposure address")
    item, = matches
    exposure = item["exposure"]
    if exposure.get(kind + "_open") is not True:
        raise ValueError("closed or consumed exposure")
    life._admit_selected_replay(core, item)
    zones = exposure["zones"]
    size = exposure["frame_count"]
    if (type(size) is not int or not 1 <= size <= tick or not zones
            or type(exposure["tick"]) is not int
            or not 0 <= exposure["time_ms"] <= core.chemistry.time_ms
            or not zones.keys() <= {row["id"] for row in item["columns"]}):
        raise ValueError("invalid exposure zones")
    for cid, zone in zones.items():
        gains = zone["gains"]
        if (type(cid) is not int or not gains
                or not zone["drives"].keys() <= gains.keys()
                or any(type(t) is not int for t in zone["drives"])
                or any(type(t) is not int or not 0 <= t < size or type(g) is not float
                       or not 0.0 < g <= 1.0 for t, g in gains.items())):
            raise ValueError("invalid exposure gain")
    return item, exposure


def settle_delayed_reward(life, core, exposure_tick, rpe):
    """One signed RPE. Chemistry is global, replay priority is addressed."""
    item, exposure = _lookup(life, core, exposure_tick, "reward")
    if not life.cfg.delayed_reward_enabled or not getattr(core, "chemistry_actuation_enabled", True):
        raise ValueError("delayed reward disabled")
    if type(rpe) not in (int, float) or not math.isfinite(rpe) or not -1 <= rpe <= 1:
        raise ValueError("delayed RPE must be in [-1, 1]")
    chem = core.chemistry
    age = chem.time_ms - exposure["time_ms"]
    if not 0 < age <= 512 or exposure_tick == chem.tick:
        raise ValueError("outcome must follow exposure by (0, 512] ms")
    # Peak at 64 ms, not at the moment of presentation.
    u = age / 64.0
    trace = u * math.exp(1.0 - u)
    # Several distinct zones may contribute per tick. Sum the locally
    # gated router shares within each frame and average across the dwell.
    size = exposure["frame_count"]
    gains = {}
    for z in exposure["zones"].values():
        for offset, g in z["gains"].items():
            gains[offset] = gains.get(offset, 0.0) + g
    weighted = 0.0
    for offset, gain in gains.items():
        elapsed = age + (size - 1 - offset)  # integrated clock is 1 ms
        if elapsed <= 512:
            ratio = elapsed / 64.0
            weighted += min(1.0, gain) * ratio * math.exp(1.0 - ratio)
    if weighted <= 0:
        raise ValueError("expired reward eligibility")
    effective = float(rpe) * weighted / size
    before = item["priority"]
    after = before * (1.0 + 0.5 * effective)
    if type(before) not in (float, int) or not all(math.isfinite(x) and x >= 0 for x in (before, after)):
        raise ValueError("invalid delayed priority")
    result = dict(tick=exposure_tick, delay_ms=age, trace=trace, effective_rpe=effective,
                  priority_before=before, priority_after=after)
    # Rejecting chemistry must not consume the ticket or change the queue.
    chem.reward(effective)
    result["chemistry"] = dict(chem.last_reward)
    item["priority"] = after
    exposure.update(reward_open=False, delayed_reward=result)
    return {**result, "chemistry": dict(result["chemistry"])}


@torch.no_grad()
def learn_role_pair(life, core, left_tick, right_tick):
    """Increase *existing* somatic separation for one trainer-declared pair.

    Work on the local, centered pre-nonlinearity branch signal. No update
    for a common shift, identical activity or absent initial preference.
    Stage every zone before publishing any change.
    """
    if left_tick == right_tick or not life.cfg.role_contrast_enabled:
        raise ValueError("role contrast requires two distinct enabled exposures")
    first, left = _lookup(life, core, left_tick, "pair")
    second, right = _lookup(life, core, right_tick, "pair")
    x, y = first["learning_receipt"], second["learning_receipt"]
    if (x.get("target_position") != y.get("target_position")
            or ("pair_id" in x and x["pair_id"] == y.get("pair_id"))):
        raise ValueError("role pairing requires aligned positions from distinct examples")
    chem = core.chemistry
    gate = float(life.modulator_bundle(core)["f_mod"])
    if not math.isfinite(gate) or gate <= 0:
        raise ValueError("closed current plasticity gate")
    plans = []
    skipped = {}
    common = left["zones"].keys() & right["zones"].keys()
    for cid in sorted((left["zones"].keys() | right["zones"].keys()) - common):
        skipped[cid] = "not_common"
    for cid in sorted(common):
        atp = float(chem.zone_atp[cid])
        if not math.isfinite(atp) or not 0 <= atp <= 1:
            raise ValueError("invalid zone ATP")
        if atp <= chem.cfg.theta_energy:
            skipped[cid] = "energy_floor"
            continue
        tree = core.moe_cortex.columns[cid].dendrite
        a, b = left["zones"][cid], right["zones"][cid]
        offsets = sorted(a["drives"].keys() & b["drives"].keys())
        if not offsets:
            skipped[cid] = "no_aligned_branch_frame"
            continue
        evidence = [(a["drives"][t], b["drives"][t],
                     min(gate, a["gains"][t], b["gains"][t]) * atp) for t in offsets]
        plan = tree.plan_role_contrast(evidence)
        if plan is None:
            skipped[cid] = "no_representable_contrast"
        else:
            plans.append((cid, tree, *plan))
    result = dict(ticks=(left_tick, right_tick), applied=bool(plans), skipped=skipped,
                  zones={cid: stats for cid, _, _, stats in plans})
    if not plans:
        result["reason"] = "no_common_zone" if not common else "no_eligible_change"
        return result
    for _, tree, candidate, _ in plans:
        tree.alpha = candidate
    for exposure, partner in ((left, right_tick), (right, left_tick)):
        exposure.update(pair_open=False, paired_tick=partner)
        for zone in exposure["zones"].values():
            zone["drives"].clear()
    return result
