"""Wave70 controls: distinguish local dose matching from divergent histories."""
from collections import Counter
from ziwago.scco.replay_mass import MASS_TOL


def concentration_summary(branch):
    captures = [c for w in branch["cycles"] for c in w["native_captures"]]
    allocated = [c["mass_receipt"]["allocation"] for c in captures if c["selected"]=="fresh"]
    focused = [a["concentration"] for a in allocated if "concentration" in a]
    counts = Counter(f["status"] for f in focused)
    post_contacts = sum(r["post_contacts"] for a in allocated for r in a["actual_by_column"])
    post_mass = sum(a["actual_post_l1"] for a in allocated)
    f = branch["aging_factorial"]
    paired = f["threshold_comparisons"].get("autonomous_ff_pair_observe")
    thresholds = paired["threshold"] if paired else None
    margin_l1 = (sum(r["margin_delta_l1_mv"] for case in thresholds["cases"].values()
                     for r in case["rows"]) if thresholds else None)
    threshold_counts = thresholds["counts"] if thresholds else None
    return {"capture_schedule":[[c["tick"],c["selected"],c.get("presentation_id")] for c in captures],
            "actual_total_l1":branch["applied_transfer_l1"], "actual_post_l1":post_mass,
            "actual_support_l1":sum(a["actual_support_l1"] for a in allocated),
            "post_contact_writes":post_contacts,
            "mean_l1_per_post_write":post_mass/post_contacts if post_contacts else None,
            "focus_status_counts":dict(counts), "focus_baseline_contacts":sum(f["baseline_contacts"] for f in focused),
            "focus_actual_contacts":sum(f["planned_nonzero_contacts"] for f in focused),
            "focus_target_l1":sum(f["target_post_l1"] for f in focused),
            "focus_shortfall_l1":sum(f["match_error_l1"] for f in focused),
            "paired_contacts":f["paired_contacts"],"paired_mass_interaction":f["mass_interaction"],
            "paired_stock_threshold_counts":(f["threshold_comparisons"].get("stock_pair_observe") or {}).get("threshold",{}).get("counts"),
            "paired_threshold_counts":threshold_counts, "paired_margin_delta_l1_mv":margin_l1,
            "paired_readout":paired["readout"] if paired else None,
            "paired_retention":paired["retention"] if paired else None,
            "matched_awake":f["matched_awake"]}


def concentration_comparison(branches):
    base,focus=(branches[n] for n in ("paced_post_specificity","paced_post_leverage"))
    b,c=map(concentration_summary,(base,focus))
    if base["start_sha256"]!=focus["start_sha256"]:
        raise RuntimeError("Unmatched Wave70 training anchor")
    clocks = [(w["cycle"],w["ticks"],w["phase_ticks"],w["natural_cycle"]) for w in base["cycles"]]
    matched_cycles = len(clocks)==6 and clocks==[(w["cycle"],w["ticks"],w["phase_ticks"],w["natural_cycle"]) for w in focus["cycles"]] and all(row[-1] for row in clocks)
    same_schedule = b["capture_schedule"]==c["capture_schedule"]
    same_total = abs(b["actual_total_l1"]-c["actual_total_l1"])<=MASS_TOL
    same_post = abs(b["actual_post_l1"]-c["actual_post_l1"])<=MASS_TOL
    same_support = abs(b["actual_support_l1"]-c["actual_support_l1"])<=MASS_TOL
    same_aging = b["matched_awake"] and c["matched_awake"]
    return {"baseline":b,"concentration":c,"matched_training_anchor":True,
            "matched_cycles":matched_cycles,"matched_capture_schedule":same_schedule,
            "matched_total_l1":same_total,"matched_post_l1":same_post,"matched_support_l1":same_support,
            "matched_aging":same_aging,
            "matched_dose_and_schedule":matched_cycles and same_schedule and same_total and same_post and same_support and same_aging,
            "interpretation":"descriptive_policy_comparison_not_identical_post_sleep_history",
            "release_permitted":False}
