"""Verify actual scoped-identifiability evidence, including unsafe diagnostic."""
import json
from pathlib import Path
def cap(r):assert r["heap"]<=4096 and r["joint_heap"]<=8192
def verify(path):
    d=json.loads(path.read_text());a=d["actual"];m=d["metrics"];mode=d["mode"];scope=sum(a["scope"]["scope"].values())
    assert d["source_a"]["source_receipts"]==d["source_b"]["source_receipts"]==8256
    for name,r in m.items():
        cap(r["initial"]);cap(r["result"])
        assert d["off_scope"][name]["refused_off_scope"]>0
    for name,v in a.items():
        assert not v["outside"].get("false_precision")
        if name!="naive"or mode!="biased":assert not v["scope"].get("false_precision")
    assert a["strict"]["scope"]["near_exact"]==0 and a["strict"]["scope"]["refused"]==scope
    if mode=="positive"and d["enriched"]:
        assert a["scope"]["scope"]["near_exact"]==scope==a["naive"]["scope"]["near_exact"]
        assert all(v["scope_rank"]==2 and v["fit_rank"]==2 and v["ok"]for v in d["rank_audit"].values())
        if path.name.startswith("locked"):
            assert all(v["structural_upper"]==2 for v in d["rank_audit"].values())
        l=d["lifecycle"];assert l["old_handles_stale"]and l["sibling_exact"]and l["after"]["scope"]["near_exact"]==scope
        for k in ("source_reissue","source_B_reissue","delayed","admitted","guard_revoke_restore"):cap(l[k])
        assert d["off_scope_after"]["refused_off_scope"]>0
    elif mode=="phase_fit":
        assert a["scope"]["scope"]["refused"]==scope and a["naive"]["scope"]["refused"]==scope
        v=d["rank_audit"]["0:0"];assert v["scope_rank"]==4 and v["fit_rank"]==2 and not v["ok"]and v["scope_uncovered"]>.1
    elif mode=="biased":
        z=a["naive"]["scope"];assert z["false_precision"]==d["held_diagonal"]["off_subspace"] and z["near_exact"]==d["held_diagonal"]["seen_subspace"]
        assert a["scope"]["scope"]["refused"]==scope and not d["rank_audit"]["0:0"]["ok"]
        ac=d["support_acquisition"];assert ac["recovered"]
        assert [x["tag"]for x in ac["records"]]==["fit","cal","guard"]and [x["active"]for x in ac["records"]]==[False,False,True]
        for x in ac["records"]:
            assert x["receipts"]==24 and not x["affected"] and x["plan"]["proof"]["ok"]and x["plan"]["initial_robust_rank"]<=3
            cap(x["admission"])
        assert ac["records"][-1]["actual"]["scope"]["near_exact"]==scope
        r=ac["guard_restore"];assert r["old_handle_stale"]and r["exact_all"]and r["actual"]["scope"]["near_exact"]==scope
        cap(ac["guard_revoke"]["admission"]);cap(r["admission"])
    else:assert a["scope"]["scope"]["refused"]==scope==a["naive"]["scope"]["refused"]
    if d.get("hybrid"):
        assert a["hybrid"]["outside"]==a["strict"]["outside"]
        assert all(v==("scope"if int(k)<2 else"strict")for k,v in m["hybrid"]["proof_modes"].items())
        assert all(v==("scope"if int(k)<2 else"strict")for k,v in d["after_proof_modes"].items())
        if mode=="biased":assert d["support_acquisition"]["guard_restore"]["actual"]["outside"]==a["hybrid"]["outside"]
        if "scope_downgrade_rejected"in d:assert d["scope_downgrade_rejected"]
    return dict(seed=d["rep"],mode=mode,hybrid=d.get("hybrid",False),scope=a["scope"]["scope"],naive=a["naive"]["scope"],outside_scope=a["scope"]["outside"],outside_strict=a["strict"]["outside"],hybrid_scope=a.get("hybrid",{}).get("scope"),
                acquired=d.get("support_acquisition",{}).get("recovered",False),heap=max(r["result"]["heap"]for r in m.values()))
if __name__=="__main__":
    p=Path(__file__).parent
    fs=sorted(p.glob("final*.json"))+sorted(p.glob("locked*.json"))+sorted(p.glob("replay*.json"))
    print(json.dumps([verify(f)for f in fs if f.stat().st_size],indent=2))
