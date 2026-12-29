"""Wave74 matched-source cue vs diffuse comparator reports."""
from collections import Counter


def strip_cue(panel, *, strip_mode=False):
    """Remove only experimental receipts to check the passive observer identity."""
    out={}
    for k,v in panel.items():
        t=v["wave69_threshold"]
        out[k]={**v,"wave69_threshold":{**{f:x for f,x in t.items() if f not in ("cue_dose","positions")},
            "positions":[{**p,"rows":[{f:x for f,x in r.items() if f!="cue" and (not strip_mode or f!="mode")} for r in p["rows"]]}
                         for p in t["positions"]]}}
    return out


FIELDS=("rows","open_contact_samples","positive_contact_term_l1","nominal_local_l1_mv",
        "requested_l1_mv","actual_l1_mv","modulated_cells","local_supra_cross_up","local_spikes_gained")


def summarize(panel):
    out={}
    for split in ("train","protected"):
        count=Counter()
        for v in panel.values():
            if v["split"]!=split:continue
            count.update(v["wave69_threshold"].get("cue_dose",{}))
            count["cases"]+=1
        out[split]={f:count[f] for f in ("cases",*FIELDS)}
    return out


def _index(panel):
    rows={}
    for key,v in panel.items():
        for p in v["wave69_threshold"]["positions"]:
            for r in p["rows"]:
                loc=(key,p["position"],tuple(p["prefix"]),r["tick"],r["column_id"])
                if loc in rows:
                    raise RuntimeError("Wave74 ambiguous comparator frame")
                rows[loc]=r
    return rows


def compare_dose(local,diffuse):
    """No imputation: realized matching after trajectories diverge is separate."""
    if set(local)!=set(diffuse):
        raise RuntimeError("Wave74 panel mismatch")
    a,b=_index(local),_index(diffuse)
    c=Counter(common_rows=len(set(a)&set(b)),local_only_rows=len(set(a)-set(b)),
              diffuse_only_rows=len(set(b)-set(a)))
    actual_gap=nominal_gap=0.
    for k in sorted(set(a)&set(b)):
        x,y=a[k]["cue"],b[k]["cue"]
        if a[k]["shape"]!=b[k]["shape"]:
            raise RuntimeError("Wave74 geometry mismatch")
        nominal=abs(x["nominal_local_l1_mv"]-y["nominal_local_l1_mv"])
        realized=abs(x["actual_l1_mv"]-y["actual_l1_mv"])
        nominal_gap+=nominal
        actual_gap+=realized
        # FP32 representation allowance, one ULP per selected cell in each
        # trajectory. Report nominal match independently of this rounding.
        rounding=sum(max(1.,abs(t))*2**-23 for t in x["stock_theta"]+y["stock_theta"])
        c["nominal_matched_rows"]+=nominal<=1e-9
        c["represented_matched_rows"]+=(nominal<=1e-9 and realized<=rounding+1e-9)
        c["same_support_signal_rows"]+=x["support_share"]==y["support_share"]
        if "origin" in x and "origin" in y:
            c["origin_common_rows"]+=1
            c["same_origin_signal_rows"]+=x["origin"]["pooled_share"]==y["origin"]["pooled_share"]
            c["same_origin_winner_rows"]+=x["origin"]["winner_index"]==y["origin"]["winner_index"]
        c["positive_nominal_matched_rows"]+=(nominal<=1e-9 and x["nominal_local_l1_mv"]>0)
    return {**dict(c),"nominal_gap_l1_mv":nominal_gap,"realized_gap_l1_mv":actual_gap,
            "all_common_nominal_matched":bool(c["common_rows"]) and c["nominal_matched_rows"]==c["common_rows"],
            "all_common_represented_matched":bool(c["common_rows"]) and c["represented_matched_rows"]==c["common_rows"],
            "semantics":"same_frame_nominal_design_dynamic_trajectories_not_forced_equal_dose"}


def reachability(passive):
    """Measure opportunity on actual selected passive frames, not a policy input.

    Candidate proposals were evaluated from that same frame's physical inputs;
    this is a strict, unrounded geometric crossing bound, not an emitted event
    or a prediction of the subsequent counterfactual trajectory.
    """
    from ziwago.organism.cue_dendritic import DENDRITIC_MODES,MAX_DENDRITIC_MV
    out={}
    for split in ("train","protected"):
        count=Counter()
        min_gap=None
        transfer=0.
        for case in passive.values():
            if case["split"]!=split:continue
            for pos in case["wave69_threshold"]["positions"]:
                for row in pos["rows"]:
                    cue=row["cue"]; d=cue.get("dendritic")
                    if d is None:raise RuntimeError("Wave75 missing passive candidate receipt")
                    count["rows"]+=1
                    transfer+=d["reallocated_l1_mv"]
                    count["redistributed_rows"]+=d["reallocated_l1_mv"]>1e-12
                    for i,(eligible,ref,down,margin,share) in enumerate(zip(
                        cue["eligible"],row["refr_open"],row["down"],row["margin_mv"],cue["support_share"],strict=True)):
                        if not eligible or not ref or down or margin>0:continue
                        gap=-margin
                        count["open_subthreshold"]+=1
                        if share>0:
                            count["supported_subthreshold"]+=1
                            min_gap=gap if min_gap is None else min(min_gap,gap)
                            count["supported_within_cap"]+=gap<MAX_DENDRITIC_MV
                            count["supported_within_wave74_cap"]+=gap<.25
                            count["wave74_nominal_reachable"]+=gap<cue["local_nominal"][i]
                        for mode in DENDRITIC_MODES:
                            count[mode+"_nominal_reachable"]+=gap<d["candidates"][mode][i]
        out[split]={f:count[f] for f in ("rows","redistributed_rows","open_subthreshold",
            "supported_subthreshold","supported_within_cap","supported_within_wave74_cap",
            "wave74_nominal_reachable",*(m+"_nominal_reachable" for m in DENDRITIC_MODES))}
        out[split].update(min_supported_gap_mv=min_gap,reallocated_l1_mv=transfer)
    return out

ORIGIN_FIELDS=("origin_rows","origin_retained_contacts","origin_reversed_contacts",
    "origin_unrecognized_contacts","origin_positive_term_l1","origin_positive_samples",
    "origin_winner_samples","origin_tie_samples")


def summarize_origin(panel):
    """All actual execution occurrences, not only common selected frames."""
    result={}
    for split in ("train","protected"):
        count=Counter()
        for case in panel.values():
            if case["split"]!=split:continue
            count.update(case["wave69_threshold"].get("cue_dose",{}))
            count["cases"]+=1
        result[split]={f:count[f] for f in ("cases",*ORIGIN_FIELDS)}
    return result
