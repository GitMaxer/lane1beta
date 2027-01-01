"""Audit matched source/target qualification, independent guard and ABA.
No fitting, no held selection.
"""
import json
from pathlib import Path
from statistics import median
here=Path(__file__).parent
rows=[json.loads(line)for line in(here/"results_final.jsonl").read_text().splitlines()]
total=dict(worlds=0,related=0,unrelated=0,random=0,source_families=0,source_receipts=0,target_receipts=0,guard_receipts=0,matched_near=0,
           matched_negative_refused=0,all_control_refusals=0,lifecycle=0,actual_fact_lifecycle=0)
heaps=[];local=[];q=[];cold=[];source_heap=[];source_raw=[];source_ms=[];target_heap=[];guard_heap=[];target_source_ms=[];tournament=[];compress=[]
for d in rows:
    print("replicate",d["replicate"])
    for k in ("source_a","source_b"):
        s=d[k];assert s["axis"]==1 and s["source_receipts"]==8256 and s["all_shared_blob_identity"]
        assert len(s["validation"])==2 and all(v["axes"]["1"]["admitted"]for v in s["validation"])
        total["source_families"]+=1;total["source_receipts"]+=s["source_receipts"];source_heap.append(s["source_heap_total"]);source_raw.append(s["source_raw_total"]);source_ms.append(s["build_ms"])
        print(k,"prior",s["prior_heap"],"shared",s["shared_laws_heap"],"cold qualified",s["cold_qualified"],"duplicate",s.get("duplicated_same_function_laws_heap"))
    for r in d["targets"]:
        total["worlds"]+=1;total[r["mode"]]+=1
        assert (r["target_fit"],r["target_cal"],r["target_guard"])==(64,128,128)
        assert r["target_source_receipts"]==1152 and r["guard_source_receipts"]==768 and all(r["no_target_checks"].values())
        total["target_receipts"]+=r["target_source_receipts"];total["guard_receipts"]+=r["guard_source_receipts"]
        target_heap.append(r["target_authority"]["total_heap"]);guard_heap.append(r["guard_authority"]["total_heap"]);target_source_ms.append(r["build_ms"]+r["guard_build_ms"]);tournament.append(r["tournament_ms"])
        for k,m in r["models"].items():
            a=r["held"][k]
            if k=="transfer_matched" and r["mode"]=="related":
                assert m["active"]==8 and m["heap"]<=4096 and m["work"]==1024
                assert a["near_exact"]==a["statuses"]["hypothesis"]==192
                total["matched_near"]+=192;heaps.append(m["heap"]);local.append(m["ms"]+m["qualification_ms"]);q.extend(v["guard_q"]for v in m["domains"])
            else:
                assert m["active"]==0 and a["statuses"].get("hypothesis",0)==0 and a["statuses"].get("no_qualified_target_law",0)==192
                if k=="transfer_matched":total["matched_negative_refused"]+=192
                else:total["all_control_refusals"]+=192
        assert r["models"]["transfer_mismatched"]["work"]==r["models"]["transfer_matched"]["work"]
        cold.append(r["models"]["cold_tt"]["work"])
        print(r["seed"],r["mode"],r["models"]["transfer_matched"]["active"],r["models"]["transfer_matched"].get("heap"))
    l=d["lifecycle"];assert l["conflict_invalidated"]and l["conflict_exact_root_ABA"]and l["source_revoke_invalidated"]and l["source_revision_new_provenance"]
    assert l["target_revoke_invalidated"]and l["guard_revoke_invalidated"]and l["explicit_requalified"]and l["old_caps_stale"]and l["same_model_predictions"]and l["mismatched_independent_prior_current"]
    total["lifecycle"]+=1;total["actual_fact_lifecycle"]+=int(l.get("target_fact_priority_and_tombstone",False))
    if d["compression"]:compress.append(dict(replicate=d["replicate"],**d["compression"]))
print(json.dumps(dict(**total,retained_cap_heap=[min(heaps),max(heaps)],matched_fit_plus_qualification_ms_median=median(local),guard_q_max=max(q),
                      cold_target_LS=[min(cold),max(cold)],source_heap_per_family=[min(source_heap),max(source_heap)],source_raw_per_family=[min(source_raw),max(source_raw)],
                      source_build_ms_median=median(source_ms),target_heap_median=median(target_heap),guard_heap_median=median(guard_heap),
                      target_source_build_ms_median=median(target_source_ms),target_tournament_ms_median=median(tournament),compression=compress),indent=2))
