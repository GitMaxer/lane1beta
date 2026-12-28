"""Recompute physical ATP and native sleep/wake/retention receipts independently."""
import argparse,gzip,json,math,statistics
from pathlib import Path


def audit(fixtures):
    summary={};total=0
    for fixture in fixtures:
        base=fixture["pre_sleep_wake"]
        base_by={r["case_id"]:r for r in base["rows"]}
        assert len(base_by)==12
        initial={k:fixture["arms"][k]["initial"] for k in fixture["arms"]}
        assert all(v==next(iter(initial.values())) for v in initial.values())
        for name,a in fixture["arms"].items():
            old=a["initial"]["atp"];source=a["initial"]["tick"];err=0.
            for i,row in enumerate(a["trace"],1):
                assert row[0]==source+i and row[6]==row[0]-1
                for x,L,y in zip(old,row[4:6],row[2:4],strict=True):
                    rate=.0005+.0002*L;target=.0005/rate
                    calc=target+(x-target)*math.exp(-rate);err=max(err,abs(calc-y))
                old=row[2:4]
            assert err<=2e-12 and len(a["trace"])==a["ticks"] and old==a["final_atp"]
            assert a["completed"]==(a["phase"]=="awake")==(a["wake_retention"] is not None)
            assert a["actual_transitions"][0]["reason"]=="requested"
            onset={x["tick"] for x in a["actual_transitions"] if x["to"]=="nrem" and x["from"]!="nrem"}
            assert len({x["bout_tick"] for x in a["scoped"]})==len(a["scoped"])
            for sc in a["scoped"]:
                assert sc["bout_tick"] in onset and sc["physical_tick"]>sc["bout_tick"]
                assert sc["bank_sha256"]==a["initial"]["bank"]
                assert sc["zone_ado"]>=.35 and sc["ach"]<=.4
                assert sc["transition_report"]["accepted"]<=sc["transition_report"]["eligible"]
            if a["completed"]:
                assert a["actual_transitions"][-1]["reason"]=="rem_recovered"
                assert statistics.mean(a["final_atp"])>=.8 and a["final_process_s"]<=.25
            total+=a["ticks"]
            s=summary.setdefault(name,dict(fixtures=0,awake=0,ticks=[],atp_at_3000=[],end_atp=[],mean_load=[],spikes=[],replays=[],swr_accepted=[],max_equation_error=0.,wake_cases=0,wake_correct=0,base_correct_matched=0,unchanged_output=0,common_onset_nll_delta=[]))
            s["fixtures"]+=1;s["awake"]+=int(a["completed"]);s["ticks"].append(a["ticks"])
            s["atp_at_3000"].append(statistics.mean(a["trace"][2999][2:4]) if len(a["trace"])>=3000 else None)
            s["end_atp"].append(statistics.mean(a["final_atp"]));s["mean_load"].append(a["mean_load"])
            s["spikes"].append(a["physical_spikes"]);s["replays"].append(a["tagged_replay_ticks"])
            s["swr_accepted"].append(sum(r["transition_report"]["accepted"] for r in a["scoped"]))
            s["max_equation_error"]=max(s["max_equation_error"],err)
            if a["wake_retention"] is not None:
                rows=a["wake_retention"]["rows"]
                assert {r["case_id"] for r in rows}==set(base_by)
                for rr in rows:
                    bb=base_by[rr["case_id"]];s["wake_cases"]+=1
                    s["wake_correct"]+=int(rr["completed_correct"]);s["base_correct_matched"]+=int(bb["completed_correct"])
                    s["unchanged_output"]+=int((rr["observed_output"],rr["finish_reason"])==(bb["observed_output"],bb["finish_reason"]))
                    p=rr["canonical_reference"]["positions"][0];q=bb["canonical_reference"]["positions"][0]
                    if p["nll"] is not None and q["nll"] is not None:
                        s["common_onset_nll_delta"].append(p["nll"]-q["nll"])
    for s in summary.values():
        d=s.pop("common_onset_nll_delta")
        s.update(common_onset_nll_count=len(d),common_onset_nll_delta=statistics.mean(d) if d else None)
    return dict(status="AUDITED_NATIVE_SLEEP_CYCLE",source_sha256=fixtures[0]["source_sha256"],physical_ticks=total,arms=summary,G3_tested=False,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--inputs",nargs="+",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--merged",type=Path,required=True)
    a=p.parse_args();rows=[]
    for f in a.inputs:
        with gzip.open(f,"rt") as s:rows.extend(json.load(s)["fixtures"])
    assert len({r["seed"] for r in rows})==len(rows) and len({r["source_sha256"] for r in rows})==1
    result=audit(rows)
    with a.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    with a.merged.open("xb") as f:
        with gzip.GzipFile(fileobj=f,mode="wb",filename="",mtime=0) as g:
            g.write(json.dumps(dict(status="NATIVE_FULL_SLEEP_RESOURCE_DIAGNOSTIC_NOT_ACCEPTED",fixtures=rows,
              G3_tested=False,release_permitted=False),separators=(",",":"),allow_nan=False).encode())
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
