"""Wave70: redistribute a pre-authorized fresh post transfer, never add mass."""
import math
from .replay_mass import MASS_TOL, bounded_capture_factor

FACTOR_MULTIPLIER = 4.
MAX_CELLS = 262144


def select_prefix(candidates, required_mass):
    """Stable cue-weighted capacity rank; stop at the first adequate prefix."""
    if not math.isfinite(required_mass) or required_mass < 0:
        raise ValueError("Invalid concentration target")
    candidates = list(candidates)
    if any(not math.isfinite(cap) or cap <= 0 or not math.isfinite(score) or score <= 0
           for _, _, _, cap, score in candidates):
        raise ValueError("Invalid concentration candidate")
    if len({r[:3] for r in candidates}) != len(candidates):
        raise ValueError("Duplicate concentration contact")
    ranked = sorted(candidates, key=lambda r: (-r[4], r[0], r[1], r[2]))
    total = 0.
    selected = []
    for row in ranked:
        if total >= required_mass:
            break
        selected.append(row)
        total += row[3]
    return selected, total


def plan_post_concentration(synapses, masks, base_factor, target):
    """Native FP32 previews on admitted cue/post contacts; no writes.

    A prefix is accepted only with strictly fewer nonzero transfers and no
    increase in post L1. Unrepresentable targets revert to the original split.
    Support is deliberately NOT computed from the concentrated mask.
    """
    import torch
    from .replay_qualification import plan_capture, preview_capture
    from ..organism.trainer_handoff import data_sha256

    if not 0 <= base_factor <= 1 or not math.isfinite(target) or target < 0:
        raise ValueError("Invalid native post allocation")
    synapses = list(synapses)
    if len({cid for cid, _, _ in synapses}) != len(synapses) or {id(s) for _, s, _ in synapses} != set(masks):
        raise ValueError("Unmatched concentration columns")
    def preview(selected, factor):
        rows = [preview_capture(s, cue, factor, contact_mask=selected[id(s)])
                for _, s, cue in synapses]
        return sum(row[0] for row in rows), sum(row[1] for row in rows)
    baseline_count, baseline_mass = preview(masks, base_factor)
    if abs(baseline_mass-target)>MASS_TOL or baseline_mass>target:
        raise RuntimeError("Unmatched native post transfer")
    limit = min(1., FACTOR_MULTIPLIER*base_factor)
    receipt = {"mode":"cue_weighted_native_capacity_prefix", "native_post_factor":base_factor,
               "factor_limit":limit, "target_post_l1":target, "baseline_contacts":baseline_count,
               "candidate_contacts":0}
    def finish(status, selected, factor, count, mass):
        return selected, {**receipt, "status":status, "factor":factor,
            "predicted_post_l1":mass, "match_error_l1":target-mass,
            "planned_nonzero_contacts":count,
            "by_column":[{"id":cid,"mask_contacts":int(selected[id(s)].sum()),
                          "indices_sha256":data_sha256(selected[id(s)].nonzero())}
                         for cid,s,_ in synapses]}
    def fallback(reason):
        return finish(reason, masks, base_factor, baseline_count, baseline_mass)
    if not target or not baseline_count:
        return fallback("zero_post")
    if limit <= base_factor or baseline_count < 2:
        return fallback("no_factor_or_contact_headroom")
    if sum(s.mask.numel() for _,s,_ in synapses)>MAX_CELLS:
        return fallback("planning_cell_limit")
    candidates = []
    for cid,s,cue in synapses:
        hit,_,_,actual = plan_capture(s,cue,limit,contact_mask=masks[id(s)])
        moved = actual.ne(0)
        coords = hit.nonzero()[moved]
        caps = actual[moved].abs()
        amplitudes = cue.to(s.mask.device).abs()[coords[:,1]]
        # Compute score in Python double precision to avoid underflow.
        candidates.extend((cid,r,c,float(cap),float(cap)*float(amp))
                          for (r,c),cap,amp in zip(coords.tolist(),caps.tolist(),amplitudes.tolist(),strict=True))
    receipt["candidate_contacts"] = len(candidates)
    prefix, capacity = select_prefix(candidates,target)
    receipt["selected_prefix_contacts"] = len(prefix)
    receipt["prefix_capacity_l1"] = capacity
    if not prefix or capacity + MASS_TOL < target:
        return fallback("insufficient_capacity")
    focused = {id(s):torch.zeros_like(masks[id(s)]) for _,s,_ in synapses}
    by_id = {cid:id(s) for cid,s,_ in synapses}
    for cid,r,c,_,_ in prefix:
        focused[by_id[cid]][r,c] = True
    if preview(focused,limit)[1]+MASS_TOL < target:
        return fallback("native_rounding_capacity")
    factor,mass = bounded_capture_factor(lambda f:preview(focused,f)[1],limit,target)
    count,verified = preview(focused,factor)
    if verified != mass or mass>target or target-mass>MASS_TOL or not 0<count<baseline_count:
        return fallback("no_mass_matched_sparse_advantage")
    return finish("concentrated",focused,factor,count,mass)
