"""Wave62: bounded cumulative lead, with a unique contact opportunity audit.

The lead moves at most half of one *future* equal slice into the current
physical NREM cycle. It never creates capacity, tags, or additional ticks.
"""
import math
from .replay_pacing import released_mass
from .replay_mass import MASS_TOL

MODES=("fixed_lead","adaptive_lead")
LEAD_FRACTION=.5


def release_with_lead(total,cycle,cycles,*,mode,applied,selected_preview=None):
    base=released_mass(total,cycle,cycles)
    if (mode not in MODES or type(applied) not in (int,float) or not math.isfinite(applied)
            or not 0<=applied<=base+MASS_TOL or selected_preview is not None and (
                type(selected_preview) not in (int,float) or not math.isfinite(selected_preview) or selected_preview<0)):
        raise ValueError("Invalid bounded replay lead evidence")
    limit=0. if cycle==cycles else LEAD_FRACTION*total/cycles
    remaining=max(0.,base-applied)
    if cycle==cycles:
        lead=0.; reason="final_cap"
    elif mode=="fixed_lead":
        lead=limit; reason="fixed_lead"
    elif selected_preview is None:
        lead=0.; reason="await_native_scan"
    else:
        lead=min(limit,max(0.,selected_preview-remaining))
        if lead<=MASS_TOL:
            lead=0.; reason="insufficient_selected_capacity"
        else:
            reason="selected_capacity_lead"
    return {"mode":mode,"base_released_cap":base,"lead_limit":limit,"lead_l1":lead,
            "released_cap":min(total,base+lead),"base_remaining_l1":remaining,
            "selected_preview_l1":selected_preview,"reason":reason}


def contact_union_profile(columns,queue,factor,opportunities):
    """Deduplicate active presynaptic cues per *native column* before preview.

    This is a union of mutable/tagged/positive physical contacts, not a
    sum over episodes; it is not guaranteed executable as one actual replay.
    """
    import torch
    from .replay_qualification import opportunity_profile
    if len(queue)!=len(opportunities):
        raise ValueError("Unmatched opportunity provenance")
    cues={}
    for record in queue:
        for item in record["columns"]:
            cid=item["id"]; cue=item["pre"]
            if cue.ndim!=1 or cue.numel()!=columns[cid].w_ff.n_pre or not bool(torch.isfinite(cue).all()):
                raise ValueError("Invalid union cue")
            active=cue.detach().ne(0)
            cues[cid]=active.clone() if cid not in cues else cues[cid]|active.to(cues[cid].device)
    union,=opportunity_profile(columns,[{"columns":[{"id":cid,"pre":cue} for cid,cue in cues.items()]}],factor)
    values=[float(r["predicted_l1"]) for r in opportunities]
    if any(not math.isfinite(v) or v<0 for v in values):
        raise ValueError("Invalid per-record preview")
    maximum=max(values,default=0.); mass=float(union["predicted_l1"]); total=sum(values)
    if maximum>mass+MASS_TOL or mass>total+MASS_TOL:
        raise RuntimeError("Contact union disagrees with physical previews")
    return {"columns":len(cues),"records":len(queue),"union":union,"max_single_l1":maximum,
            "sum_candidate_l1":total,"max_fraction_of_union":min(1.,maximum/mass) if mass else None,
            "sum_to_union_ratio":total/mass if mass else None}
