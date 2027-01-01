"""Verify sealed fresh aggregate evidence without rerunning numerical fit."""
import json
from pathlib import Path
from statistics import median
def verify(path):
    d=json.loads(path.read_text());r=d["result"];U=r["underpowered"];i=r["domain"];s=str(i);records=r["records"]
    assert d["source_a"]["source_receipts"]==d["source_b"]["source_receipts"]==8256
    assert len(records)==9 and r["final_exact"] and r["old_a_stale"]and r["old_b_stale"]
    assert records[0]["stage"]=="initial"
    before=records[0];outside=before["held"]["outside"];scope=sum(before["held"]["scope"].values())
    for k,x in enumerate(records):
        assert x["held"]["outside"]==outside and sum(x["held"]["scope"].values())==scope
        assert x["admission"]["heap"]<=4096 and x["admission"]["joint_heap"]<=8192
        allowed=(not U and k in (0,2,4,8))
        assert x["held"]["scope"]["near_exact"]==(scope if allowed else 0)
        if k:
            assert all(x["source_current"])and len(x["target_pin"])==len(x["guard_pin"])==64
            assert not any(v["guard_active"]for v in x["local_control"].values())
            if k in (1,2,3,4,7,8):
                assert x["admission"]["preselected"][s]==(1 if k<3 else 0)
                assert x["admission"]["guard"][s]["active"]==allowed
            else:assert not x["admission"]["preselected"]
            assert x["update"]["ops"]>0
            assert x["target_check"]["chains"]==192 and x["guard_check"]["chains"]==128
            if k>1:
                if k%2==0:
                    assert x["target_pin"]==records[k-1]["target_pin"] and x["guard_pin"]!=records[k-1]["guard_pin"]
                else:
                    assert x["target_pin"]!=records[k-1]["target_pin"] and x["guard_pin"]==records[k-1]["guard_pin"]
    assert [x["family"]for x in r["source_events"]]==[0,1]
    assert not r["source_events"][0]["switched_domain_affected"]
    assert r["source_events"][1]["switched_domain_affected"]!=U
    for x in r["source_events"]:assert x["source_aba_stale"]and x["reissued"]and x["exact_outputs"]
    if path.name.startswith("locked"):assert r["partial_transaction_rollback"]
    return dict(seed=d["replicate"],scope_near=sum(x["held"]["scope"]["near_exact"]for x in records),scope_refused=sum(x["held"]["scope"]["refused"]for x in records),
                outside_near=sum(x["held"]["outside"]["near_exact"]for x in records),outside_refused=sum(x["held"]["outside"]["refused"]for x in records),
                max_heap=max(x["admission"]["heap"]for x in records),max_joint=max(x["admission"]["joint_heap"]for x in records),
                source_ops=sum(x.get("update",{}).get("ops",0)for x in records),median_admission_ms=median(x["admission"]["wall_ms"]for x in records[1:]))
if __name__=="__main__":
    p=Path(__file__).parent
    files=[p/"final_281200.json",p/"final_281300.json"]
    locked=p/"locked_281500.json"
    if locked.exists()and locked.stat().st_size:files.append(locked)
    print(json.dumps([verify(f)for f in files],indent=2))
