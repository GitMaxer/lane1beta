"""Audit packed/isolated capability research without fitting or held tuning."""
import json
from pathlib import Path
from statistics import median
here=Path(__file__).parent
rows=[json.loads(line)for line in(here/"results_final.jsonl").read_text().splitlines()]
total={n:dict(held_pred=0,held_near=0,refused=0,source_ops=0,no_law=0,heap=[],LS=[],random_inside=0,random_outside=0,max_records=0,read_ms=[],tournament_peak=[])for n in ("object_bank","packed_bank","scheduled_exact","domain")}
handles=0;stream=[]
for d in rows:
    assert len(d["stages"])==9
    print(d["seed"],"baseline domains",d["baseline_domain"]["active"])
    for s in d["stages"]:
        dm=s["domain"];handles+=dm["unaffected_handles"];assert dm["heap"]<=4096
        if "stream_model_peak_heap"in dm:stream.append(dm["stream_model_peak_heap"])
        for n in total:
            t=total[n]
            if n=="domain":
                r=dm;k=r["chosen"];m=dict(heap=r["heap"],work=r["work"],edit_count=r["records"]);a=r["actual"]
            else:
                r=s["policies"][n];k=r["chosen"];m=r.get("methods",{}).get(k,{});a=r["actual"]
            pred=sum(a[v]["statuses"].get("hypothesis",0)for v in ("inside","outside"))
            near=sum(a[v]["near_exact"]for v in ("inside","outside"))
            t["held_pred"]+=pred;t["held_near"]+=near;t["refused"]+=192-pred;t["source_ops"]+=s["source_ops"]
            if s["stage"]==6:
                t["random_inside"]+=a["inside"]["statuses"].get("hypothesis",0);t["random_outside"]+=a["outside"]["near_exact"]
            if not k:t["no_law"]+=1;assert pred==0;continue
            assert m["heap"]<=4096;t["heap"].append(m["heap"]);t["LS"].append(m["work"])
            t["max_records"]=max(t["max_records"],m.get("edit_count",0))
            if n!="domain":assert m.get("domain_outside_exact",True)
            if "actual_read_ms"in r:t["read_ms"].append(r["actual_read_ms"])
            if "tournament_candidate_heap"in r:t["tournament_peak"].append(r["tournament_candidate_heap"])
        print(s["stage"],*[s["policies"][n]["chosen"]for n in ("object_bank","packed_bank","scheduled_exact")],dm["chosen"],dm["heap"],dm["active"])
for t in total.values():
    assert t["random_inside"]==0 and t["held_pred"]==t["held_near"]
    t["LS_total"]=sum(t["LS"])
    for k in ("heap","LS","read_ms","tournament_peak"):
        v=t[k];t[k]=dict(min=min(v),max=max(v),median=median(v))if v else {}
print(json.dumps(dict(policies=total,unchanged_handle_identity_checks=handles,stream_peak=max(stream)if stream else None),indent=2))
s=json.loads((here/"support_result.json").read_text())
assert s["initial_cal"]==11 and s["pre_domain"]["active"]==list(range(1,8))and s["post_domain"]["active"]==list(range(8))
a=s["post_domain"]["actual"];assert a["inside"]["near_exact"]==a["inside"]["statuses"]["hypothesis"] and a["outside"]["near_exact"]==a["outside"]["statuses"]["hypothesis"]
print("support",a["inside"]["near_exact"],a["outside"]["near_exact"],s["post_domain"]["heap"])
guards=[json.loads(l)for l in(here/"results_guard.jsonl").read_text().splitlines()]
for g in guards:
    assert g["joint_rule_guard_heap"]<=4096 and g["aba"]["old_guard_stale"]and g["aba"]["new_provenance"]and g["same_inherited_spec"]
    assert g["held"]["retained"]==g["held"]["retained_near"]
    print("guard",g["seed"],g["inherited_family"],g["held"],g["joint_rule_guard_heap"])
