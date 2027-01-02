"""Audit the scalar native receipt without pretending success is acquisition."""
import argparse,json,math
from pathlib import Path
NAMES=("A","B","C")
def verify(d):
    assert d["stochastic"] and d["restored"] and d["rollback"] and not d["quick"]
    pp=d["phase_panels"]
    assert [p["stage"] for p in pp]==["agn9-fitA","agn9-calA","agn9-fitB","agn9-calB","agn9-priorB","agn9-fitC","agn9-calC","agn9-priorC","agn9-heldA","agn9-heldB","agn9-heldC","agn9-transfer"]
    for p in pp:
        assert p["ticks"]==p["history"]+4*sum(len(r["metrics"]) for r in p["rows"])+len(p["restored_physical"])
        assert all(p["restored_physical"])
        assert 0<=p["max_realized_margin_error"]<2e-4
        for r in p["rows"]:
            for name,m in r["metrics"].items():
                assert len(m["pairs"])==2 and all(v["bits"]>=0 for v in m["pairs"])
                x=r["retention"][name];assert 0<=x["spike_exact"]<=x["total"]==4 and 0<=x["mesh_exact"]<=4
                a,b=r["context_retention"][name];assert 0<=a<=b
    assert sum(p["ticks"] for p in pp)==d["actual_ticks"]==1753
    assert sum(p["predictor_slots"] for p in pp)==d["realized_margin_slots"]
    assert max(p["max_realized_margin_error"] for p in pp)==d["max_realized_margin_error"]
    assert sum(len(p["restored_physical"]) for p in pp)==1
    checks=[c for p in pp for r in p["rows"] for c in r["checks"]]
    for k,v in d["checks"].items():assert v==sum(c[k] for c in checks)
    assert d["checks"]["common_noise_slots"]==d["checks"]["background_mask_equal"]
    assert d["checks"]["admitted_slots"]<=d["checks"]["possible_slots"]
    sealed=[]
    for i,t in enumerate(d["training"]):
        assert t["stage"]==NAMES[i]
        g=t["gate"]
        a=g["fast"];b=g["compact"]
        expected=g["changed"] and g["capacity_ok"] and a["calibrated"] and b["calibrated"] and g["old_ok"] and g["fast_old_ok"]
        assert bool(g["admitted"])==bool(expected)
        assert all(0<=r<=4 for r in t["stable_ranks"])
        assert all(0<=r<=32 for r in t["witness_ranks"])
        if g["admitted"]:
            assert t["actual_update_norm"]>1e-12
            assert len(g["prior"])==len(sealed) and len(g["fast_prior"])==len(sealed)
            for x in (a,b):
                assert x["gain"]>0 and x["positive_phases"]>=2 and x["context_sign_available"]>0
                assert x["context_sign_retained"]==x["context_sign_available"] and x["metabolic_ok"]
                assert x["load_after"]<=x["load_limit"] and x["atp_debt_after"]<=x["atp_debt_limit"]
            for x in g["prior"]+g["fast_prior"]:
                assert x["group"] in sealed and x["old_distinct_pairs"]>0 and x["spike_exact"]==x["mesh_exact"]==x["total"]
            sealed.append(i)
        else:assert t["actual_update_norm"]==0.
        for r in t["proposals"]:
            for x in (r["soft"],r["hard"]):
                if x["changed"]:
                    assert x["protected_error"]<=1e-9 and x["compression_protected_error"]<=1e-9
                    assert x["fast_rank"]<=6 and x["compact_rank"]<=4
        assert t["memory_bytes"]==8*((d["neurons"]+67)*sum(t["stable_ranks"])+67*sum(t["witness_ranks"]))
    assert [NAMES[i] for i in sealed]==d["sealed"]
    for i,name in enumerate(NAMES):
        r=d["held"][name];p=next(x for x in pp if x["stage"]=="agn9-held"+name)
        for arm,m in r["metrics"].items():
            pairs=[v for x in p["rows"] for v in x["metrics"][arm]["pairs"]]
            assert m["role_pairs"]==len(pairs)==8
            assert m["distinct"]==sum(v["bits"]>0 for v in pairs)
            assert m["equal_count_distinct"]==sum(v["bits"]>0 and v["equal_count"] for v in pairs)
        for k,v in r["final_retention"].items():assert v==sum(x["retention"]["afterB"][k] for x in p["rows"])
        a=r["metrics"];g=a["after"]["score"]-a["before"]["score"]
        assert math.isclose(r["own_gain"],g,abs_tol=1e-12)
        acq=bool(i in sealed and g>1e-12 and a["after"]["distinct"]>0)
        old=r["final_retention"];ret=bool(acq and old["spike_exact"]==old["mesh_exact"]==old["total"] and old["old_distinct_pairs"]>0)
        assert r["acquired_held"]==acq and r["retained_after_all"]==ret
    assert d["three_skill_retention"]==bool(len(sealed)==3 and all(x["retained_after_all"] for x in d["held"].values()))
    assert d["stable_bytes"]==8*(d["neurons"]+67)*sum(d["stable_ranks"])
    assert d["witness_bytes"]==8*67*sum(d["witness_ranks"])
    assert d["actual_memory_bytes"]==d["stable_bytes"]+d["witness_bytes"]
    return dict(seed=d["seed"],actual_ticks=d["actual_ticks"],sealed=d["sealed"],
                three_skill_retention=d["three_skill_retention"],compressed_updates=d["compressed_updates"],
                actual_memory_bytes=d["actual_memory_bytes"],max_realized_margin_error=d["max_realized_margin_error"],
                retained={k:v["retained_after_all"] for k,v in d["held"].items()},receipt_verified=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("receipt",type=Path);a=p.parse_args()
    print(json.dumps(verify(json.loads(a.receipt.read_text())),indent=2,allow_nan=False))
