"""Scalar receipt and persisted experimental local state verification."""
import json,sys
from pathlib import Path
from agn10_manifold import Stable

def verify(r):
    assert r["version"]=="AGN10-adaptive-manifold-v1" and r["rollback"] and r["native_weight_writes"]==0
    assert len(r["stages"])==3 and r["actual_ticks"]==sum(p["ticks"] for p in r["panels"])>0
    assert r["realized_margin_slots"]>0 and r["max_realized_margin_error"]<2e-4
    prev=[Stable(r["neurons"]).digest() for _ in range(r["columns"])]
    accepted=[]
    for s in r["stages"]:
        assert s["before"]==prev
        assert (s["joint"] is None)==(s["proposal_norm"]<=1e-12)
        assert (s["cal"] is not None)==(s["joint"] is not None and s["joint"]["passed"])
        assert (s["confirm"] is not None)==(s["cal"] is not None and s["cal"]["passed"])
        if s["solo"] is not None:assert s["confirm"]["passed"] and all(w["capacity_ok"] for w in s["witness"])
        if s["accepted"]:
            assert s["cal"]["passed"] and s["confirm"]["passed"] and s["solo"]["passed"] and s["after"]!=s["before"]
            if accepted:assert len(s["prior"])==len(accepted) and all(t["exact_nonempty"] for t in s["prior"])
            else:assert s["prior"] is None
            assert s["held"] is not None;accepted.append(s["stage"])
        else:assert s["after"]==s["before"] and s["held"] is None
        prev=s["after"]
    assert len(accepted)==r["admitted_updates"] and prev==r["final_digest"]
    ss=[Stable.from_state(s) for s in r["final_state"]]
    assert len(ss)==r["columns"] and [s.digest() for s in ss]==prev
    assert sum(s.nbytes for s in ss)==r["memory_bytes"] and all(len(s.atoms)==len(accepted) for s in ss)
    assert len(r["final_retention"])==max(0,len(accepted)-1)
    for p in r["panels"]:
        n=sum(len(x["metrics"]) for x in p["rows"])
        assert p["ticks"]==p["history"]+4*n and p["predictor_slots"]>0
        if "manifold" in p:
            a=p["manifold"];k=len(p["rows"][0]["metrics"])
            assert a["pack_calls"]==k*a["matched_physical_slots"]
            assert a["active_calls"]==k*a["active_physical_slots"]<=a["pack_calls"]
            assert a["hard_matched_calls"]==k*a["hard_matched_physical_slots"]<=a["active_calls"]
    return dict(valid=True,seed=r["seed"],ticks=r["actual_ticks"],
        proposals=sum(s["proposal_norm"]>1e-12 for s in r["stages"]),
        joint_fit_pass=sum(bool(s["joint"] and s["joint"]["passed"]) for s in r["stages"]),
        accepted=len(accepted),held_pass=sum(bool(s["held"] and s["held"]["passed"]) for s in r["stages"]),
        continual_exact_nonempty=bool(len(accepted)>=2 and all(s["held"]["passed"] for s in r["stages"] if s["accepted"]) and all(x["exact_nonempty"] and x["prior_held_passed"] for x in r["final_retention"])),
        reasons=[s["reason"] for s in r["stages"]])
if __name__=="__main__":print(json.dumps(verify(json.loads(Path(sys.argv[1]).read_text())),allow_nan=False))
