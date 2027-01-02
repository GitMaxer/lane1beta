"""Fail closed on mismatched physical denominators, cohort or durable writes.
A verified negative means a valid experiment, NOT successful acquisition.
"""
import json,sys
from pathlib import Path

def verify(r):
    assert r["version"]=="AGN9C-context-sealed-v1" and r["rollback"] and r["admitted_updates"]==0
    assert r["actual_ticks"]==sum(p["ticks"] for p in r["phase_panels"])>0
    assert len(r["stages"])==3
    assert r["realized_margin_slots"]>0
    assert r["max_realized_margin_error"]<2e-4
    for p in r["phase_panels"]:
        n=sum(len(x["metrics"]) for x in p["rows"])
        assert p["ticks"]==p["history"]+4*n
        assert p["predictor_slots"]>0
        if "fiber" in p:
            f=p["fiber"]
            assert f["pack_calls"]==5*f["matched_physical_slots"]
            assert f["active_calls"]==5*f["active_physical_slots"]<=f["pack_calls"]
            assert f["changed_locked"]==0
            assert max(f["max_context_error"],f["max_chord_error"],f["max_locked_error"])<=1e-8
    for s in r["stages"]:
        assert (s["cal"] is None)==(s["proposed_norm"]<=1e-12)
        assert (s["confirm"] is not None)==(s["cal"] is not None and s["cal"]["passed"])
        assert (s["held"] is not None)==(s["confirm"] is not None and s["confirm"]["passed"])
        assert s["qualified"]==(s["held"] is not None and s["held"]["passed"])
        for x in s["evidence"]:assert x["eligible_slots"]>=0 and x["protected_error"]<=1e-9
    return dict(valid=True,seed=r["seed"],ticks=r["actual_ticks"],
        proposals=sum(s["proposed_norm"]>1e-12 for s in r["stages"]),
        qualified=sum(s["qualified"] for s in r["stages"]),durable_writes=0,
        reasons=[s["reason"] for s in r["stages"]])
if __name__=="__main__":print(json.dumps(verify(json.loads(Path(sys.argv[1]).read_text())),allow_nan=False))
