"""Audit locked raw data; no fit or held selection."""
from pathlib import Path
import json
from statistics import median
from .policy import PERIODIC,BYTE_CAP,ROOT_CAP,TX_LAW_CAP,CAP
here=Path(__file__).parent
rows=[json.loads(line)for line in(here/"results_final.jsonl").read_text().splitlines()]
policies=("strict_local","periodic_exact","periodic_tolerant")
totals={p:dict(predicted=0,near_exact=0,refused=0,random_inside_predicted=0,random_outside_exact=0,full=0,nonexact_outside_stages=0,
               changed_exterior_cells=0,max_exterior_delta=0.,no_law=0,heap=[],prior_roots=[],joint_law=[],LS=[],tournament=[],confirm=0)for p in policies}
for d in rows:
    assert tuple(d["periodic"])==PERIODIC and len(d["stages"])==12 and d["reserved_fit"]==32
    assert d["stages"][8]["rolled_back"] and d["stages"][10]["aba"]["old_stale"] and d["stages"][10]["aba"]["semantic_restored"]
    assert d["stages"][-1]["fit_count"]==480 and d["stages"][0]["fit_count"]==448
    print(d["seed"],"source ops",sum(s["source_ops"]for s in d["stages"]))
    for p in policies:
        t=totals[p];choices=[]
        for s in d["stages"]:
            r=s["policies"][p];k=r["chosen"];a=r["actual"];choices.append(k)
            n=sum(a[v]["statuses"].get("hypothesis",0)for v in ("inside","outside"))
            near=sum(a[v]["near_exact"]for v in ("inside","outside"))
            t["predicted"]+=n;t["near_exact"]+=near;t["refused"]+=192-n
            if s["stage"]==3:
                t["random_inside_predicted"]+=a["inside"]["statuses"].get("hypothesis",0)
                t["random_outside_exact"]+=a["outside"]["near_exact"]
            if not k:t["no_law"]+=1;continue
            m=r["methods"][k]
            assert m["heap"]<=BYTE_CAP
            if "transaction_law_heap"in m:
                assert m["transaction_law_heap"]<=TX_LAW_CAP and m["old_root_extra_bytes"]<=ROOT_CAP and m["edit_count"]<=CAP
                t["joint_law"].append(m["transaction_law_heap"]);t["prior_roots"].append(m["old_root_extra_bytes"])
            if not m.get("domain_outside_exact",True):
                assert p=="periodic_tolerant" and k.startswith("full-") and s["stage"] in PERIODIC
                t["nonexact_outside_stages"]+=1
                t["changed_exterior_cells"]+=m["domain_outside_cells"]-m["domain_outside_exact_count"]
                t["max_exterior_delta"]=max(t["max_exterior_delta"],m["domain_outside_max_delta"])
            t["heap"].append(m["heap"]);t["LS"].append(m["work"])
            if "tournament_ms"in r:t["tournament"].append(r["tournament_ms"])
            t["full"]+=int(k.startswith("full-") or k=="global-restart");t["confirm"]+=int(k=="confirm-existing")
        print(p,choices)
for p,t in totals.items():
    for key in ("heap","prior_roots","joint_law","LS","tournament"):
        v=t[key];t[key]=dict(min=min(v),max=max(v),median=median(v))if v else {}
print(json.dumps(totals,indent=2))
stress=json.loads((here/"results_stress.json").read_text())
s=stress["stages"];assert len(s)==10 and stress["seed"]==276221
assert [r["policies"]["strict_local"]["chosen"]for r in s]==["flat-slice","flat-slice","scope-abstain",None,None,None,None,"global-restart","full-warm","confirm-existing"]
failure=s[3]["policies"]["strict_local"]["methods"]
assert failure["flat-slice"]["budget_refused"] and failure["scope-abstain"]["budget_refused"] and not failure["full-warm"]["admitted"]
assert failure["flat-slice"]["outside_max_delta"]==0 and failure["flat-slice"]["inside"]["mae"]<1e-6
assert s[6]["rolled_back"] and s[8]["aba"]["old_stale"] and s[8]["aba"]["semantic_restored"]
for r in s[3:7]:
    assert all(r["policies"]["strict_local"]["actual"][v]["statuses"].get("hypothesis",0)==0 for v in ("inside","outside"))
for r in s[7:]:
    assert sum(r["policies"]["strict_local"]["actual"][v]["near_exact"]for v in ("inside","outside"))==192
print("stress: bounded failure, no stale capability, global restart, ABA and zero-refit acquisition verified")
