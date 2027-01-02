"""Scalar receipt audit. Verify physical denominators and non-vacuous gates.
Success means receipt consistency, not acquisition success.
"""
import argparse,json,math
from pathlib import Path
def verify(d):
    assert d["stochastic"] and d["rollback"] and not d["quick"]
    pp=d["phase_panels"]
    assert [p["stage"] for p in pp]==["fitA","calA","fitB","calB","protectedA","heldA","heldB","transfer"]
    for p in pp:
        assert p["ticks"]==p["history"]+sum(4*len(r["metrics"]) for r in p["rows"])+len(p["restored_physical"])
        assert all(p["restored_physical"])
        assert 0<=p["max_realized_margin_error"]<2e-4
        for r in p["rows"]:
            for name,m in r["metrics"].items():
                assert len(m["pairs"])==2 and all(v["bits"]>=0 for v in m["pairs"])
                x=r["retention"][name];assert 0<=x["spike_exact"]<=x["total"]==4 and 0<=x["mesh_exact"]<=4
                a,b=r["context_retention"][name];assert 0<=a<=b
    assert sum(p["ticks"] for p in pp)==d["actual_ticks"]==1503
    assert sum(p["predictor_slots"] for p in pp)==d["realized_margin_slots"]
    assert max(p["max_realized_margin_error"] for p in pp)==d["max_realized_margin_error"]
    assert sum(len(p["restored_physical"]) for p in pp)==1
    checks=[c for p in pp for r in p["rows"] for c in r["checks"]]
    for k,v in d["checks"].items():assert v==sum(c[k] for c in checks)
    assert d["checks"]["common_noise_slots"]==d["checks"]["background_mask_equal"]
    assert d["checks"]["admitted_slots"]<=d["checks"]["possible_slots"]
    for t in d["training"]:
        g=t["chosen"]
        if g is None:assert t["accepted_norm"]==0
        else:
            assert g["admitted"] and g["positive_phases"]>=2 and g["gain"]>0
            assert g["context_sign_available"]>0 and g["context_sign_retained"]==g["context_sign_available"]
            assert math.isclose(t["accepted_norm"],t["proposed_norm"]*g["scale"],abs_tol=1e-12)
            if t["stage"]=="B":
                a=g["prior"];assert a["spike_exact"]==a["mesh_exact"]==a["total"]
    for p in pp[-3:]:
        r=d["results"][p["stage"]]
        for name,m in r["metrics"].items():
            pairs=[v for x in p["rows"] for v in x["metrics"][name]["pairs"]]
            assert m["role_pairs"]==len(pairs)==8
            assert m["distinct"]==sum(v["bits"]>0 for v in pairs)
            assert m["equal_count_distinct"]==sum(v["bits"]>0 and v["equal_count"] for v in pairs)
            for k,v in r["prior_retention"][name].items():assert v==sum(x["retention"][name][k] for x in p["rows"])
    a,b=d["results"]["heldA"]["metrics"],d["results"]["heldB"]["metrics"]
    old=d["results"]["heldA"]["prior_retention"]["afterB"]
    A=bool(d["training"][0]["accepted_norm"]>0 and a["afterA"]["score"]>a["fixed"]["score"] and a["afterA"]["distinct"]>0)
    B=bool(A and d["training"][1]["accepted_norm"]>0 and b["afterB"]["score"]>b["afterA"]["score"] and old["spike_exact"]==old["mesh_exact"]==old["total"] and old["old_distinct_pairs"]>0)
    assert d["qualified_A"]==A and d["qualified_B_retaining_A"]==B
    assert len(d["receiver_ranks"])==d["columns"] and all(0<=r<=4 for r in d["receiver_ranks"])
    assert d["receiver_bytes"]==8*(d["neurons"]+67)*sum(d["receiver_ranks"])
    return dict(seed=d["seed"],actual_ticks=d["actual_ticks"],accepted_norms=[t["accepted_norm"] for t in d["training"]],
                qualified_A=A,qualified_B_retaining_A=B,old_A_retention=old,receiver_bytes=d["receiver_bytes"],
                max_realized_margin_error=d["max_realized_margin_error"],receipt_verified=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("receipt",type=Path);a=p.parse_args()
    print(json.dumps(verify(json.loads(a.receipt.read_text())),indent=2,allow_nan=False))
