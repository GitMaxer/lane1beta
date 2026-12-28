#!/usr/bin/env python3
"""Aggregate completed evidence only; never count nested interrupted attempts."""
import argparse,json
from pathlib import Path
PHASES={597:"native_margin_geometry_v597",598:"native_source_causal_v598",599:"native_query_geometry_v599",
600:"native_mode_learning_v600",601:"native_theta_dwell_v601",602:"native_convex_margin_v602",603:"native_theta_ordered_v603",
604:"native_radius_control_v604",605:"native_phase_freshness_v605",606:"native_address_discrimination_v606",
607:"native_phase_calibration_v607",608:"native_protected_margin_v608",609:"native_role_phase_v609"}
FIELDS=("completed_panels","source_stores","physical_learning_ticks","physical_capture_ticks","physical_query_ticks","physical_background_ticks",
        "free_cases","physical_free_ticks","correct_across_matched_arms")
def aggregate(root):
    phases={}
    for v,sub in PHASES.items():
        row=dict.fromkeys(FIELDS,0);row["incomplete_root_panels"]=[];row["excluded_nested_attempts"]=[]
        path=root/sub
        for p in sorted(path.glob("seed-*.json")):
            d=json.loads(p.read_text())
            if d.get("status")!="complete":
                row["incomplete_root_panels"].append(p.name);continue
            row["completed_panels"]+=1
            row["source_stores"]+=len(d.get("source_observations",d.get("observations",[])))
            row["physical_learning_ticks"]+=d.get("training_ticks",0)
            row["physical_capture_ticks"]+=d.get("capture_ticks",0)
            row["physical_query_ticks"]+=d.get("query_ticks",0)
            row["physical_background_ticks"]+=d.get("protected_capture",{}).get("physical_ticks",0)
            for a in d.get("arms",{}).values():
                row["free_cases"]+=len(a["rows"]);row["physical_free_ticks"]+=a["physical_ticks"]
                row["correct_across_matched_arms"]+=a["completed_correct"]
        row["excluded_nested_attempts"]=[str(p.relative_to(path)) for p in sorted(path.glob("*/seed-*.json"))]
        phases[str(v)]=row
    totals={k:sum(r[k] for r in phases.values()) for k in FIELDS}
    totals["total_measured_physical_ticks"]=sum(totals[k] for k in FIELDS if k.startswith("physical_"))
    return dict(phases=phases,totals=totals,notes=[
        "Repeated source stores across isolated panels, not unique facts.",
        "Free cases include matched stock/control/candidate arms, not independent samples of overall accuracy.",
        "Physical query ticks include scouts, dwell and restored branches; capture ticks include discarded scouts.",
        "Nested interrupted attempts and incomplete root panels excluded, V610 input-only audit has no physical ticks.",
        "Counts are from completed JSON evidence, not continuous wall time, GPU or energy measurements."])
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();d=aggregate(a.root);a.out.write_text(json.dumps(d,indent=2)+"\n");print(d["totals"])
if __name__=="__main__":main()
