"""Wave72: same-prewrite coverage evidence and descriptive policy controls."""
from collections import Counter
from ziwago.scco.replay_mass import MASS_TOL
from tools.probes.replay_concentration import concentration_summary


def coverage_comparison(branches):
    old=branches["paced_post_leverage"]
    new=branches["paced_post_coverage"]
    a,b=map(concentration_summary,(old,new))
    if len({v["start_sha256"] for v in branches.values()})!=1:
        raise RuntimeError("Unmatched Wave72 trained anchors")
    def clocks(x):
        return [(w["cycle"],w["ticks"],w["phase_ticks"],w["natural_cycle"]) for w in x["cycles"]]
    matched_cycles=len(clocks(old))==6 and clocks(old)==clocks(new) and all(v[-1] for v in clocks(new))
    focus=[c["mass_receipt"]["allocation"]["concentration"] for w in new["cycles"]
           for c in w["native_captures"] if c["selected"]=="fresh"]
    comparable=[f["coverage"] for f in focus if f["coverage"] is not None]
    local={"captures":len(focus),"profiled_captures":len(comparable),
           "statuses":dict(Counter(f["status"] for f in focus)),
           "baseline_row_writes":sum(p["baseline"]["row_count"] for p in comparable),
           "capacity_reference_row_writes":sum(p["capacity_reference"]["row_count"] for p in comparable),
           "coverage_row_writes":sum(p["actual"]["row_count"] for p in comparable),
           "baseline_contact_writes":sum(p["baseline"]["contacts"] for p in comparable),
           "capacity_reference_contact_writes":sum(p["capacity_reference"]["contacts"] for p in comparable),
           "coverage_contact_writes":sum(p["actual"]["contacts"] for p in comparable),
           "all_profiled_rows_preserved":bool(comparable) and all(p["all_baseline_rows_preserved"] for p in comparable),
           "capacity_reference_row_distance_sum":sum(p["capacity_reference"]["row_distance"] for p in comparable),
           "coverage_row_distance_sum":sum(p["row_distance"] for p in comparable),
           "matched_local_post_l1":bool(focus) and all(0<=f["match_error_l1"]<=MASS_TOL for f in focus)}
    gates={"matched_training_anchor":True,"matched_cycles":matched_cycles,
           "matched_capture_schedule":a["capture_schedule"]==b["capture_schedule"],
           "matched_total_l1":abs(a["actual_total_l1"]-b["actual_total_l1"])<=MASS_TOL,
           "matched_post_l1":abs(a["actual_post_l1"]-b["actual_post_l1"])<=MASS_TOL,
           "matched_support_l1":abs(a["actual_support_l1"]-b["actual_support_l1"])<=MASS_TOL,
           "matched_aging":a["matched_awake"] and b["matched_awake"]}
    return {"same_prewrite":local,"capacity_policy":a,"coverage_policy":b,**gates,
            "matched_dose_and_schedule":all(gates.values()),
            "origin_status":new["aging_factorial"].get("origin_probe",{}).get("status"),
            "cross_policy_semantics":"descriptive_different_native_histories","release_permitted":False}
