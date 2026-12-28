#!/usr/bin/env python3
"""Aggregate completed physical panels only, input-only audits separately."""
import argparse,json
from pathlib import Path
PHASES={613:"native_open_role_continual_v613",615:"native_priority_continual_v615",
        616:"native_hippocampus_first_v616",618:"native_eos_factor_v618"}
def aggregate(root):
    panels={};totals=dict(completed_panels=0,source_stores=0,learning_ticks=0,capture_ticks=0,free_cases=0,free_ticks=0)
    for v,sub in PHASES.items():
        rows=[]
        for p in sorted((root/sub).glob("seed-*.json")):
            d=json.loads(p.read_text())
            if d.get("status")!="complete":
                rows.append(dict(file=p.name,status=d.get("status"),excluded=True));continue
            ev=[d["A_pre"],d["A_pre_open"],d["B_pre"]]+[a for vs in d["arms"].values() for a in vs.values()]
            row=dict(file=p.name,status="complete",completed_panels=1,
              source_stores=len(d["A_source_observations"])+len(d["B_source_observations"]),
              learning_ticks=d["A_training_ticks"]+d["B_training_ticks"],
              capture_ticks=sum(d[k+"_capture_ticks"] for k in ("A_pre","A_post","B_post")),
              free_cases=sum(a["case_count"] for a in ev),free_ticks=sum(a["physical_ticks"] for a in ev),
              paired_arms={k:dict(A_correct=v["A"]["completed_correct"],B_correct=v["B"]["completed_correct"]) for k,v in d["arms"].items()})
            for k in totals:totals[k]+=row[k]
            rows.append(row)
        panels[str(v)]=rows
    totals["total_measured_ticks"]=totals["learning_ticks"]+totals["capture_ticks"]+totals["free_ticks"]
    return dict(panels=panels,totals=totals,notes=["Completed repeated actual panels, not distinct facts.",
        "Free cases count matched controls and candidates.", "V611/V612/V614 input-only localization and V617 archive-only audits have no physical ticks and are reported separately.",
        "V618 same seed6091 repeat isolates readout factors; not an independent seed."])
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();d=aggregate(a.root);a.out.write_text(json.dumps(d,indent=2)+"\n");print(d["totals"])
if __name__=="__main__":main()
