"""Wave74 matched-source cue vs diffuse comparator reports."""
from collections import Counter


def strip_cue(panel):
    """Remove only experimental receipts to check the passive observer identity."""
    out={}
    for k,v in panel.items():
        t=v["wave69_threshold"]
        out[k]={**v,"wave69_threshold":{**{f:x for f,x in t.items() if f not in ("cue_dose","positions")},
            "positions":[{**p,"rows":[{f:x for f,x in r.items() if f!="cue"} for r in p["rows"]]}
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
        c["positive_nominal_matched_rows"]+=(nominal<=1e-9 and x["nominal_local_l1_mv"]>0)
    return {**dict(c),"nominal_gap_l1_mv":nominal_gap,"realized_gap_l1_mv":actual_gap,
            "all_common_nominal_matched":bool(c["common_rows"]) and c["nominal_matched_rows"]==c["common_rows"],
            "all_common_represented_matched":bool(c["common_rows"]) and c["represented_matched_rows"]==c["common_rows"],
            "semantics":"same_frame_nominal_design_dynamic_trajectories_not_forced_equal_dose"}
