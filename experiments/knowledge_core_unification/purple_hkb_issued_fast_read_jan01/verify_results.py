"""Verify retained actual matched evidence, identity negatives and source costs."""
import json
from pathlib import Path
from statistics import median
def cap(x):assert x["heap"]<=4096 and x["joint_heap"]<=8192
def verify(path):
    d=json.loads(path.read_text())
    for x in d["initial"]:cap(x["initial"]);cap(x["split"])
    assert all(d["negatives"].values())and all(v["exact_rollback"]for v in d["partial"].values())
    assert d["memory"]["fast_model"]<=4096 and d["memory"]["classic_model"]<=4096 and d["memory"]["cold_model"]<=4096
    if "cold_joint_model"in d["memory"]:assert d["memory"]["cold_joint_model"]<=8192
    assert d["cold"]["exact_outputs"];cap(d["cold"]["admission"])
    for a in (d["initial_audit"],d["final_audit"]):
        assert len(a["sources"])==8 and len(a["leaves"])==7
        if "prior_reconstruction"in a:assert len(a["prior_reconstruction"])==2 and all(len(v["source_laws"])==3 and all(x["cal_max"]<=1e-6 for x in v["source_laws"])for v in a["prior_reconstruction"])
    if "prior_reconstruction"in d["cold"]:assert len(d["cold"]["prior_reconstruction"])==2
    if "forged_prior_negatives"in d:assert all(x["refused"]for x in d["forged_prior_negatives"].values())
    assert all(x["exact"]and x["dependent"]and x["unaffected"]for x in d["source_conflicts"])
    assert d["switch"]["exact_unaffected"]and d["wide"]["exact"]
    assert d["switch"]["delayed"]["fast"]["admission"]["active"]!=d["switch"]["opened"]["fast"]["admission"]["active"]
    assert all(v["extra_heap"]>0 for v in d["source_issue"])
    assert all(v["source_receipts"]==8256 for v in d["source_summaries"])
    if all("private_backing_heap"in x["source_memory"]for v in d["source_summaries"]for x in v["owners"]):
        assert all(x["source_memory"]["private_backing_heap"]>0 for v in d["source_summaries"]for x in v["owners"])
    ratios={}
    for k in ("scalar","batch","actual"):
        rows=d["performance"][k]+d["final_performance"][k]
        if k=="actual":
            for v in rows:
                assert v["classic"]["near_exact"]==v["fast"]["near_exact"] and v["classic"]["refused"]==v["fast"]["refused"] and v["classic"]["wrong"]==v["fast"]["wrong"]==0
            ratios[k]=median(v["classic"]["wall_ms"]/v["fast"]["wall_ms"]for v in rows)
        else:ratios[k]=median(v["classic"]/v["fast"]for v in rows)
    updates=d["switch"]["target"]+d["switch"]["guard"]+[d["wide"]["wide_revision"],d["wide"]["inactive_revision"]]
    for v in updates:
        assert v["classic"]["affected"]==v["fast"]["affected"]
        assert v["proof_scan_check"]==v["fast"]["extra"]["receipt_proof_scan_rows"]
        if "receipt_proof_scan_rows"in v["classic"]["extra"]:
            assert v["classic"]["extra"]["receipt_proof_scan_rows"]>=v["fast"]["extra"]["receipt_proof_scan_rows"]
    return dict(seed=d["rep"],scale=d.get("scale",False),ratio=ratios,model=d["memory"]["fast_model"],
                exact_actual=sum(v["fast"]["near_exact"]for v in d["performance"]["actual"]+d["final_performance"]["actual"]),
                refused=sum(v["fast"]["refused"]for v in d["performance"]["actual"]+d["final_performance"]["actual"]),source_bootstrap_ms=sum(v["target_ms"]for v in d["source_issue"]),cold_ms=d["cold"]["wall_ms"],source_prior_rebuild="prior_reconstruction"in d["cold"])
if __name__=="__main__":
    p=Path(__file__).parent
    fs=sorted(p.glob("final*.json"))+sorted(p.glob("locked*.json"))
    rows=[verify(f)for f in fs if f.stat().st_size]
    source=[]
    for f in p.glob("source_cost*.json"):
        if not f.stat().st_size:continue
        d=json.loads(f.read_text());assert d["rollback_exact"]and all(v["exact"]for v in d["updates"])
        source.append(dict(seed=d["seed"],batches=len(d["updates"]),extra_heap=[v["extra_heap"]for v in d["bootstrap"]]))
    print(json.dumps(dict(matched=rows,source_cost=source),indent=2))
