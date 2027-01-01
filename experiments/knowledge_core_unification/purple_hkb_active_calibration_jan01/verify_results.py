"""Audit locked raw acquisition and held evidence without refitting."""
from pathlib import Path
import json
from statistics import median
here=Path(__file__).parent
rows=[json.loads(line)for line in(here/"results_final.jsonl").read_text().splitlines()]
total={n:dict(worlds=0,source_ops=0,source_bytes=0,source_wall=[],source_only=[],tape_only=[],selection=[],author=[],proof=[],tournament=[],ticket_heap=[],law_heap=[],joint_heap=[],source_heap_delta=[],cal_n=[],fit_n=[],pair_gain=[],selected_LS=[],structured_inside_pred=0,structured_inside_near=0,structured_inside_refused=0,random_inside_pred=0,random_inside_refused=0,outside_near=0,rule_near=0,rule_pred=0,rule_max_error=0.,neg_refused=0,exact_exterior=0,ABA=0)for n in ("passive","targeted")}
for d in rows:
    assert not d.get("not_underpowered")and d["metadata_only_selection"] and d["budget_per_partition"]==16
    assert d["predeclared_support"]["fit_count"]>=24 and d["predeclared_support"]["cal_count"]<12
    assert d["arms"]["passive"]["held"]["rule"]==d["arms"]["targeted"]["held"]["rule"]
    print(d["seed"],d["regime"],d["predeclared_support"])
    for n,r in d["arms"].items():
        t=total[n];x=r["acquisition"];k=x["chosen"];m=x["methods"][k];a=r["held"];c=x["certificate"]
        assert r["drift"]["chosen"].endswith("scope-abstain") and r["hidden_addition_refused"] and r["wrong_root_refused"]
        assert m["admitted"] and m["domain_outside_exact"] and m["heap"]<=4096 and m["transaction_law_heap"]<=8192
        assert m["old_root_extra_bytes"]<=2_000_000 and c["ticket_extra_heap"]<=2_000_000
        assert c["unchanged"]==608 and c["old_chain_identity"]==608 and c["added"]==32 and c["added_receipts"]==192 and c["new_entities"]==128
        assert x["full_fit_count"]==496 and x["full_cal_count"]==144
        assert r["acquisition_source"]["ops"]==192 and r["aba"]["revoke"]["ops"]==192 and r["aba"]["reacquire"]["ops"]==192
        assert r["aba"]["old_stale"] and r["aba"]["semantic_equal_new_provenance"] and r["aba"]["all_categorical_predictions_exact"]
        for v in ("inside","outside"):
            assert a[v]["statuses"].get("hypothesis",0)==a[v]["near_exact"]
        inside=a["inside"]["statuses"].get("hypothesis",0);inside_n=sum(a["inside"]["statuses"].values())
        if d["regime"]=="structured":
            t["structured_inside_pred"]+=inside;t["structured_inside_near"]+=a["inside"]["near_exact"];t["structured_inside_refused"]+=inside_n-inside
        else:
            assert inside==0;t["random_inside_pred"]+=inside;t["random_inside_refused"]+=inside_n-inside
        t["worlds"]+=1;t["source_ops"]+=r["acquisition_source"]["ops"];t["source_bytes"]+=r["acquisition_source"]["raw_write_bytes"]
        t["source_wall"].append(r["acquisition_source"]["wall_ms"]);t["source_only"].append(r["acquisition_source"]["source_ms"]);t["tape_only"].append(r["acquisition_source"]["tape_ms"])
        t["selection"].append(r["selector_ms"]);t["author"].append(r["author_ms"]);t["proof"].append(x["proof_ms"]);t["tournament"].append(x["tournament_ms"])
        t["ticket_heap"].append(c["ticket_extra_heap"]);t["law_heap"].append(m["heap"]);t["joint_heap"].append(m["transaction_law_heap"]);t["source_heap_delta"].append(x["source_heap_delta"])
        t["cal_n"].append(x["cal_support"]["n"]);t["fit_n"].append(x["fit_support"]["n"]);t["pair_gain"].append(x["cal_support"]["pairs"]-r["drift"]["cal_support"]["pairs"])
        t["selected_LS"].append(m["work"]);t["outside_near"]+=a["outside"]["near_exact"];t["rule_near"]+=a["rule"]["near_exact"];t["rule_pred"]+=a["rule"]["statuses"].get("hypothesis",0);t["rule_max_error"]=max(t["rule_max_error"],a["rule"]["max_error"]or 0.);t["neg_refused"]+=a["negative"]["statuses"].get("no_qualified_law",0)
        t["exact_exterior"]+=m["domain_outside_exact_count"];t["ABA"]+=1
        print(n,k,"fit/cal",x["fit_support"]["n"],x["cal_support"]["n"],"held inside",inside,"/",inside_n,"heap",m["heap"])
for t in total.values():
    for k in ("source_wall","source_only","tape_only","selection","author","proof","tournament","ticket_heap","law_heap","joint_heap","source_heap_delta","cal_n","fit_n","pair_gain","selected_LS"):
        v=t[k];t[k]=dict(min=min(v),max=max(v),median=median(v))
print(json.dumps(total,indent=2))
