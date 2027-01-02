"""Recompute compact AGN7 evidence independently of the campaign aggregator."""
import argparse,json,math
from pathlib import Path

def verify(d):
    assert d["rollback"] and d["stochastic"]
    panels=d["phase_panels"]
    assert [p["stage"] for p in panels]==["fitA","calA","fitB","calB","B-protected-A","held","old-A-independent-phase"]
    ticks=0;checks=[]
    for p in panels:
        expected=p["history"]
        for r in p["rows"]:
            expected+=4*len(r["metrics"])+2*int("noise_probe" in r)
            assert len(r["checks"])==4
            checks.extend(r["checks"])
            assert r["role_background_mask_equal"]<=r["role_noise_slots"]
            for a,m in r["metrics"].items():
                assert len(m["pairs"])==2 and len(m["score"])==d["columns"]
                assert all(x["bits"]>=0 and x["equal_count"]==(x["counts"][0]==x["counts"][1]) for x in m["pairs"])
                assert math.isclose(m["mean_score"],sum(m["score"])/len(m["score"]),abs_tol=1e-14)
                assert abs(m["spike_cosine"])<=1.0000000001 and abs(m["mesh_cosine"])<=1.0000000001
            if "noise_probe" in r:
                assert r["noise_probe"]["common"]["bits"]==0 and r["noise_probe"]["common"]["mesh_difference"]==0
        assert p["ticks"]==expected
        ticks+=expected
    assert ticks==d["actual_ticks"]
    if not d["quick"]:assert ticks==888
    for k in d["checks"]:assert d["checks"][k]==sum(c[k] for c in checks)
    for i,stage in enumerate(("A","B")):
        t=d["training"][i];g=t["gate"]
        assert t["stage"]==stage
        assert g["accepted"]==(g["gain"]>1e-12 and g["context_retained"]==g["context_available"] and g["old_exact"])
        if not g["accepted"]:assert t["accepted_norm"]==0
    held=panels[5]["rows"]
    for a,m in d["held"].items():
        rr=[r["metrics"][a] for r in held];pairs=[v for r in rr for v in r["pairs"]]
        assert m["role_pairs"]==len(pairs)
        assert m["distinct"]==sum(v["bits"]>0 for v in pairs)
        assert m["equal_count_distinct"]==sum(v["bits"]>0 and v["equal_count"] for v in pairs)
        assert m["conditional_denominator"]==sum(v["both_nonzero"] for v in rr)
        assert math.isclose(m["unconditional_spike_cosine"],sum(v["spike_cosine"] for v in rr)/len(rr),abs_tol=1e-14)
        assert math.isclose(m["score"],sum(v["mean_score"] for v in rr)/len(rr),abs_tol=1e-14)
    old=[r["A_B_retention"] for r in panels[6]["rows"]]
    for k,v in d["old_A_retention"].items():assert v==sum(r[k] for r in old)
    return dict(seed=d["seed"],actual_ticks=ticks,checks=d["checks"],matched_role_noise_slots=d["matched_role_noise_slots"],
                held=d["held"],training=d["training"],old_A_retention=d["old_A_retention"],
                noise_probes=d["noise_probes"])

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("files",type=Path,nargs="+");p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    rows=[verify(json.loads(p.read_text())) for p in a.files]
    a.output.write_text(json.dumps(dict(actual_ticks=sum(x["actual_ticks"] for x in rows),rows=rows),indent=2,allow_nan=False)+"\n")
    print("verified independent",len(rows),"receipts",sum(x["actual_ticks"] for x in rows),"actual ticks")
