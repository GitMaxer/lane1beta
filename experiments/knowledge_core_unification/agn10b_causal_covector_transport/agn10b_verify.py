"""Scalar receipt and persisted experimental local state verification."""
import json,sys
from pathlib import Path
from agn10b_transport import Stable,ARMS,MATCHED

def verify(r):
    assert r["version"]=="AGN10B-causal-covector-v1" and r["rollback"] and r["native_weight_writes"]==0
    assert len(r["stages"])==3 and r["actual_ticks"]==sum(p["ticks"] for p in r["panels"])>0
    assert r["realized_margin_slots"]>0 and r["max_realized_margin_error"]<2e-4
    prev=[Stable(r["neurons"]).digest() for _ in range(r["columns"])]
    accepted=[]
    for s in r["stages"]:
        assert s["before"]==prev
        assert (s["joint"] is None)==(s["proposal_norm"]<=1e-12)
        assert (s["cal"] is not None)==(s["proposal_norm"]>1e-12)
        if s["joint"] is not None:
            j=s["joint"];q=j["standalone"]
            assert j["passed"]==bool(q["passed"] and j["matched_available"]>0)
            assert q["passed"]==bool(q["active_endpoints"] and q["new_role_bits"]>0 and q["context_lost"]==0 and q["lost_role_bits"]==0)
            assert j["legacy_available"]<=j["matched_available"]
        assert (s["confirm"] is not None)==(s["joint"] is not None and s["joint"]["passed"] and s["cal"]["passed"])
        if s["solo"] is not None:assert s["confirm"]["passed"] and all(w["capacity_ok"] for w in s["witness"])
        if s["accepted"]:
            assert s["joint"]["passed"] and s["cal"]["passed"] and s["confirm"]["passed"] and s["solo"]["passed"] and s["after"]!=s["before"]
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
        if "transport" in p:
            a=p["transport"];k=len(p["rows"][0]["metrics"])
            assert a["pack_calls"]==k*a["matched_physical_slots"]
            assert a["active_calls"]==k*a["active_physical_slots"]<=a["pack_calls"]
            assert a["legacy_matched_calls"]==k*a["legacy_matched_physical_slots"]<=a["active_calls"]
            assert 0<=a["max_constraint_error"]<1e-6 and 0<=a["max_stationarity_error"]<1e-6
            if k==len(ARMS):
                assert set(a["actual_margin_audit"])==set(ARMS[1:])
                for name,b in a["actual_margin_audit"].items():
                    assert b["compared_slots"]==a["matched_physical_slots"]
                    assert b["changed_cells"]*k==a["changed_cells"][name]
                    assert b["changed_conductance_slots"]<=(a["legacy_matched_physical_slots"] if name=="legacy" else a["active_physical_slots"])
                    assert b["positive_utility_slots"]+b["negative_utility_slots"]<=b["compared_slots"]
                if a["active_calls"]:assert a["expected_utility"]["learned"]>0.
    return dict(valid=True,seed=r["seed"],ticks=r["actual_ticks"],
        proposals=sum(s["proposal_norm"]>1e-12 for s in r["stages"]),
        joint_fit_pass=sum(bool(s["joint"] and s["joint"]["passed"]) for s in r["stages"]),
        physical_cal=sum(s["cal"] is not None for s in r["stages"]),
        active_cal_slots=sum(s["cal"]["transport"]["active_physical_slots"] for s in r["stages"] if s["cal"]),
        legacy_matched_cal_slots=sum(s["cal"]["transport"]["legacy_matched_physical_slots"] for s in r["stages"] if s["cal"]),
        accepted=len(accepted),held_pass=sum(bool(s["held"] and s["held"]["passed"]) for s in r["stages"]),
        continual_exact_nonempty=bool(len(accepted)>=2 and all(s["held"]["passed"] for s in r["stages"] if s["accepted"]) and all(x["exact_nonempty"] and x["prior_held_passed"] for x in r["final_retention"])),
        reasons=[s["reason"] for s in r["stages"]])
if __name__=="__main__":print(json.dumps(verify(json.loads(Path(sys.argv[1]).read_text())),allow_nan=False))
