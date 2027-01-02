"""Independent scalar verification of a private physical schedule pilot."""
import json,math,sys,hashlib
from pathlib import Path
from agn10d_eligibility import MATCH_TOL,HORIZON,ACTION_TICKS,matched_receipt
from schedule_lock import EventDoseSchedule

def verify(r):
    assert r["version"]=="AGN10D-schedule-lock-pilot-v1" and r["seed"]==19383 and r["device"]=="cpu"
    assert r["rollback"] and r["native_weight_writes"]==r["admitted_updates"]==0
    assert r["actual_ticks"]==sum(p["ticks"] for p in r["panels"])==950
    assert r["max_realized_margin_error"]==max(p["max_realized_margin_error"] for p in r["panels"])<2e-4
    for p in r["panels"]:
        arms=tuple(p["rows"][0]["metrics"])
        assert p["ticks"]==p["history"]+4*len(p["rows"])*len(arms)
        assert len(p["rows"])==len(p["sessions"])*HORIZON
        for s in p["sessions"]:
            assert tuple(s["costs"])==arms and all(len(a)==4 for a in s["costs"].values())
            for paths in s["costs"].values():
                for x in paths:EventDoseSchedule.from_receipt(x)
    p=r["panels"][-1]
    assert p["stage"]=="agn10-calA" and [s["phase"] for s in p["sessions"]]==[3,13,34,61]
    out=dict(positive_pairs=0,exact_total_atom=0,exact_step_atom=0,positive_scheduled_events=0,exact_positive_events=0,
        unmatched_positive_events=0,complete_matched_active_groups=0,release_records=0)
    matched_groups=[]
    for s in p["sessions"]:
        all_exact=True;any_positive=False
        for a,b in zip(s["costs"]["temporal"],s["costs"]["no_trace_locked"],strict=True):
            target=EventDoseSchedule.from_receipt(a);actual=EventDoseSchedule.from_receipt(b)
            m=matched_receipt(a,b);keys=set(target.entries)|set(actual.entries)
            exact=m["exact"] and all(abs(target.entries.get(k,0.)-actual.entries.get(k,0.))<=MATCH_TOL for k in keys)
            all_exact&=exact;any_positive|=a["total_dose"]>MATCH_TOL
            if m["positive"]:
                out["positive_pairs"]+=1;out["exact_total_atom"]+=int(m["exact"]);out["exact_step_atom"]+=int(exact)
            for k,v in target.entries.items():
                if v<=MATCH_TOL:continue
                out["positive_scheduled_events"]+=1
                same=abs(v-actual.entries.get(k,0.))<=MATCH_TOL
                out["exact_positive_events"]+=int(same);out["unmatched_positive_events"]+=int(not same)
            for row in b["actions"]:
                expected=target.target(row["zone"],row["atom"],row["step"])
                assert row["target_dose"]==expected
                assert not row["trace_enabled"] and row["trace_active"]==0
                assert 0<=row["dose"]<=row["offered"]+1e-7
                assert row["dose"]==0 or (row["utility"]>0 and abs(row["dose"]-expected)<=MATCH_TOL and row["step"]<ACTION_TICKS)
                if row["step"]>=ACTION_TICKS:out["release_records"]+=1
        if all_exact and any_positive:matched_groups.append((s["phase"],s["group"]))
    out["complete_matched_active_groups"]=len(matched_groups)
    diffs=[row["metrics"]["temporal"]["mean_score"]-row["metrics"]["no_trace_locked"]["mean_score"] for row in p["rows"] if (row["phase"],row["group"]) in matched_groups]
    difference=math.fsum(diffs)/len(diffs) if diffs else None
    for k,v in out.items():assert r["result"][k]==v,(k,r["result"][k],v)
    observed=r["result"]["matched_subset_difference"]
    assert ((observed is None and difference is None) or (difference is not None and abs(observed-difference)<1e-12))
    return dict(valid=True,seed=r["seed"],ticks=r["actual_ticks"],**out,matched_subset_difference=difference,
        admitted_updates=0,rollback=True,native_weight_writes=0)

if __name__=="__main__":
    path=Path(sys.argv[1]);raw=path.read_bytes();r=json.loads(raw);v=verify(r)
    print(json.dumps(v,allow_nan=False))
    if len(sys.argv)>2:
        agg={k:value for k,value in r.items() if k!="panels"}|dict(verified=v,receipt_sha256=hashlib.sha256(raw).hexdigest())
        Path(sys.argv[2]).write_text(json.dumps(agg,indent=2,allow_nan=False)+"\n")
