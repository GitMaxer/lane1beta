"""Wave57 read-only analysis of a committed response and teacher boundaries."""
from collections import Counter
from statistics import mean
from tools.probes.causal_context_atlas import _require
from tools.probes.contextual_sequence import continuation_evidence
from ziwago.organism.closure_credit import BOUNDARIES


def closure_evidence(row):
    """Diagnose actual committed surface and EOS AFTER prompt-only generation."""
    evidence=continuation_evidence(row)
    if not evidence["available"]:
        return {"available":False,"status":"unavailable","preterminal_correct":None,
                "surface_end_correct":None,"exact_closure":None,"committed_eos":False}
    ids=tuple(row["surface_ids"])
    options=tuple(tuple(o) for o in row["expected_ids"])
    _require(bool(options) and all(bool(o) for o in options),"Missing reference surface")
    eos=evidence["committed_eos"]
    full=any(ids==o for o in options)
    pre=any(ids[:len(o)-1]==o[:-1] for o in options)
    end=any(len(ids)>=len(o) and ids[:len(o)]==o for o in options)
    if full:
        status="exact_closure" if eos else "missing_eos"
    elif end:
        status="surface_overrun"
    elif any(ids==o[:-1] for o in options):
        status="missing_surface_end" if eos else "unfinished_surface"
    elif pre:
        status="wrong_surface_end"
    else:
        status="interior_miss"
    return {"available":True,"status":status,"preterminal_correct":pre,
            "surface_end_correct":end,"exact_closure":full and eos,"committed_eos":eos}


def annotate_closure(panel):
    for row in panel.values():
        row["wave57_closure"]=closure_evidence(row)
        e=row["wave57_closure"]
        _require(not e["available"] or e["exact_closure"]==(row["status"]=="correct"),
                 "Closure evidence contradicts native exact recall")
    return panel


def boundary_summary(lessons):
    groups={b:[] for b in BOUNDARIES}
    for l in lessons:
        for i,p in enumerate(l["positions"]):
            c,r = p["transition_credit"],p["receipt"]
            b="eos" if i==len(l["targets"])-1 else "surface_end" if i==len(l["targets"])-2 else "interior"
            _require(c["boundary"]==r["wave57_boundary"]==b and c["position"]==i
                     and c["scored"]==(r["loss_status"]=="scored")
                     and .25<=c["wave56_gain_factor"]<=c["gain_factor"]<=1.
                     and (c["closure_mode"]!="wave56" or c["wave56_gain_factor"]==c["gain_factor"])
                     and (b!="interior" or c["wave56_requested_fraction"]==c["requested_fraction"]
                          and c["wave56_gain_factor"]==c["gain_factor"]),
                     "Invalid independent closure credit")
            groups[b].append(p)
    result={}
    for b,rows in groups.items():
        scored=[p for p in rows if p["receipt"]["loss_status"]=="scored"]
        ctrl=[p["transition_credit"] for p in rows]
        result[b]={"planned":len(rows),"scored":len(scored),
            "correct_before_update":sum(p["predicted_id"]==p["receipt"]["target_token_id"] for p in scored),
            "mean_nll":mean(p["receipt"]["loss"] for p in scored) if scored else None,
            "mean_competition_margin":mean(p["transition_credit"]["competition_margin"] for p in scored) if scored else None,
            "weak_scored":sum(p["transition_credit"]["closure_weak"] for p in scored),
            "gain_sum":sum(p["gain"] for p in rows),
            "added_gain_positions":sum(c["gain_factor"]>c["wave56_gain_factor"] for c in ctrl),
            "additional_boundary_contrasts":sum(c["boundary_foil"] is not None and
                 c["requested_fraction"]>c["wave56_requested_fraction"] and c["native_contrast"] is not None for c in ctrl),
            "confusion_foils":dict(Counter(c["boundary_foil"] for c in ctrl if c["boundary_foil"] is not None))}
    return result
