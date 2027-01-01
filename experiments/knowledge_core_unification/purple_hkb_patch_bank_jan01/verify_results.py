"""Audit saved fresh per-stage source/fit/cal/held results without retuning."""
import json
from pathlib import Path
from statistics import median
from .bank import BYTE_CAP,ROOT_CAP,TX_LAW_CAP,CAP
here=Path(__file__).parent
rows=[json.loads(line)for line in(here/"results_final.jsonl").read_text().splitlines()]
total=dict(worlds=len(rows),source_ops=0,structured_pred=0,structured_refused=0,negative_outside=0,negative_inside_refused=0,previous_unknown_refused=0,rule_pred=0,random_arb_refused=0,cal_outside_exact=0,aba=0)
heaps=[];roots=[];joint=[];work=[];wall=[];full=[];gains=[];edits=[]
for d in rows:
    assert len(d["stages"])==4
    for s in d["stages"]:
        k=s["chosen"];assert k is not None
        m=s["methods"][k];a=s["actual"];assert m["admitted"] and m["outside_exact"]==m["outside_n"] and all(v["gate"]for v in m["protected_domains"])
        assert m["heap"]<=BYTE_CAP and m["transaction_law_heap"]<=TX_LAW_CAP and m["old_root_extra_bytes"]<=ROOT_CAP and m["edit_count"]<=CAP
        heaps.append(m["heap"]);roots.append(m["old_root_extra_bytes"]);joint.append(m["transaction_law_heap"]);edits.append(m["edit_count"])
        total["source_ops"]+=s["changed_sources"];total["cal_outside_exact"]+=m["outside_exact"]
        assert s["rule_same"]
        for v in ("inside","outside","rule"):
            assert a[v]["statuses"].get("hypothesis",0)==a[v]["near_exact"]
        total["rule_pred"]+=a["rule"]["near_exact"];total["random_arb_refused"]+=a["negative"]["statuses"].get("no_qualified_law",0)
        if s["stage"]<3:
            total["structured_pred"]+=a["inside"]["near_exact"]+a["outside"]["near_exact"]
            total["structured_refused"]+=192-a["inside"]["near_exact"]-a["outside"]["near_exact"]
            work.append(m["work"]);wall.append(m["ms"]+m["certification_and_cal_ms"])
            if m["work"]:
                f=s["methods"]["full-warm"]["work"];full.append(f);gains.append(f/m["work"])
        else:
            assert k.endswith("scope-abstain") and a["inside"]["near_exact"]==0
            total["negative_inside_refused"]+=a["inside"]["statuses"].get("law_outside_domain",0)
            total["negative_outside"]+=a["outside"]["near_exact"]
            total["previous_unknown_refused"]+=a["outside"]["statuses"].get("law_outside_domain",0)
            assert s["aba"]["old_stale"] and s["aba"]["semantic_restored"] and s["aba"]["explicit_scope_rebind"]
            total["aba"]+=1
    print(d["seed"],[(s["chosen"],s["methods"][s["chosen"]]["edit_count"])for s in d["stages"]])
print(json.dumps(dict(**total,retained_heap=[min(heaps),max(heaps)],old_root_extra=[min(roots),max(roots)],joint_law_heap=[min(joint),max(joint)],ls_work=[min(work),max(work)],warm_full_local_ls_ratio=[min(gains),median(gains),max(gains)],local_candidate_wall_ms_median=median(wall),max_edits=max(edits)),indent=2))
