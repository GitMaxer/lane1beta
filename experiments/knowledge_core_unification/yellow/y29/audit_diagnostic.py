"""Recompute retrospective ranking metrics; bind evidence to Y24 raw audits."""
import json,math
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
r=json.load((root/"interference_diagnostic.json").open())
assert len(r)==4
counts=0
for owner in r:
    p=root.parent/"y24"/"evidence"/(owner["raw"].removesuffix(".jsonl")+".audit.json")
    native=json.load(p.open());assert native["status"]=="INDEPENDENT_Y24_Q8_AUDIT_PASS"and native["raw_sha256"]==owner["raw_sha256"]
    records=owner["records"];assert len(records)==len({x["source"]for x in records})==72
    for name,rows in [("all",records),("nonlatest_scored_wave",[x for x in records if x["recency"]>0]),("earlier_contexts",[x for x in records if int(x["source"].split("-")[1])<6])]:
        metric=owner["metrics"][name];bad=[x for x in rows if not x["actual_held_exact"]];good=[x for x in rows if x["actual_held_exact"]]
        assert metric["cases"]==len(rows)and metric["wrong"]==len(bad)
        for k,m in (("predicted_margin",-1),("initial_margin",-1),("margin_change",-1),("recency",1)):
            pairs=[1 if a[k]*m>b[k]*m else .5 if a[k]==b[k]else 0 for a in bad for b in good]
            auc=sum(pairs)/len(pairs)
            top=sorted(rows,key=lambda x:-x[k]*m)[:12]
            assert abs(auc-metric[k+"_auc"])<1e-12 and sum(not x["actual_held_exact"]for x in top)==metric[k+"_top12_wrong"]
    counts+=owner["training_updates"]
print(f"INDEPENDENT_Y29_RANK_AUDIT_PASS: 4 Y24 source hashes, {counts} actual replay-update records, 288 held diagnostics")
