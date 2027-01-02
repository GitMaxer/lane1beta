"""Independent scalar validation of the exploratory risk-face pilot."""
import argparse,json,hashlib
from pathlib import Path
from verify import audit_panel,gate,receipts,finite_tree,TOL

def verify_pilot(r,prior):
    finite_tree(r)
    assert r["version"]=="AGN10E-risk-face-pilot-v1" and r["seed"]==prior["seed"]==19603
    assert r["complete"] and r["rollback"] and r["native_weight_writes"]==r["admitted_updates"]==0
    p=r["panels"];assert len(p)==2 and r["actual_ticks"]==sum(x["ticks"] for x in p)==523
    first=audit_panel(p[0],.025,("base",),(1,2,7,22,55,89),2)
    second=audit_panel(p[1],.025,("base","temporal","pullback"),(1,2),1)
    # Reproduction of the original physical control trajectory, not a
    # claim of an independent seed. Compare measured receipts and score.
    old=prior["panels"][5]
    assert len(old["sessions"])==len(p[1]["sessions"])
    for a,b in zip(old["sessions"],p[1]["sessions"],strict=True):
        assert (a["phase"],a["group"])==(b["phase"],b["group"])
        for x,y in zip(a["costs"]["pullback"],b["costs"]["pullback"],strict=True):
            assert receipts(x)==receipts(y)
    for x,y in zip(old["rows"],p[1]["rows"],strict=True):
        for arm in ("base","pullback"):
            assert x["metrics"][arm]["mean_score"]==y["metrics"][arm]["mean_score"]
            assert x["role_guard"][arm]==y["role_guard"][arm]
            assert x["context_retention"][arm]==y["context_retention"][arm]
    calls=r["fallback_calls"]
    assert all(0<=x["trials"]<=4 and x["locked"] in range(9) and (not x["rescued"] or x["trials"]>0 and x["locked"]>0) for x in calls)
    rescue=sum(x["rescued"] for x in calls)
    assert rescue<=second["arm_events"]["temporal"].get("positive",0)
    return dict(valid=True,seed=r["seed"],actual_ticks=r["actual_ticks"],scope=r["scope"],rollback=True,
        native_weight_writes=0,admitted_updates=0,elapsed_seconds=r["elapsed_seconds"],
        direct_solver_calls=len(calls),fallback_trials=sum(x["trials"] for x in calls),
        fallback_invocations=sum(x["trials"]>0 for x in calls),exact_rescues=rescue,
        control_same_receipts_and_score=True,arms={a:gate(p[1],a) for a in ("base","temporal","pullback")},
        event_aggregates=second["arm_events"])

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("receipt",type=Path);p.add_argument("prior",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();raw=a.receipt.read_bytes();s=verify_pilot(json.loads(raw),json.loads(a.prior.read_bytes()))
    s["receipt_sha256"]=hashlib.sha256(raw).hexdigest();a.out.write_text(json.dumps(s,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:s[k] for k in ("valid","seed","actual_ticks","fallback_invocations","exact_rescues")}))
