"""Independent scalar receipt verification. No torch/native imports."""
import json,sys,math
from pathlib import Path
from agn10b_transport import Stable
from agn10c_temporal import HORIZON,ACTION_TICKS,DOSE,ARMS

def verify(r):
    assert r["version"]=="AGN10C-temporal-causal-v1" and r["rollback"] and r["native_weight_writes"]==0
    assert r["horizon"]==HORIZON and r["action_ticks"]==ACTION_TICKS and r["dose_cap"]==DOSE
    assert r["actual_ticks"]==sum(p["ticks"] for p in r["panels"])>0
    assert r["realized_margin_slots"]==sum(p["predictor_slots"] for p in r["panels"])>0 and r["max_realized_margin_error"]<2e-4
    prev=[Stable(r["neurons"]).digest() for _ in range(r["columns"])];accepted=[]
    for s in r["stages"]:
        assert s["before"]==prev
        assert (s["cal"] is not None)==(s["proposal_norm"]>1e-12)
        assert (s["confirm"] is not None)==bool(s["cal"] and s["cal"]["passed"])
        if s["solo"] is not None:assert s["confirm"]["passed"] and all(w["capacity_ok"] for w in s["witness"])
        if s["accepted"]:
            assert s["cal"]["passed"] and s["confirm"]["passed"] and s["solo"]["passed"] and s["after"]!=s["before"] and s["held"] is not None
            if accepted:assert len(s["prior"])==len(accepted) and all(t["exact_nonempty"] for t in s["prior"])
            else:assert s["prior"] is None
            accepted.append(s["stage"])
        else:assert s["after"]==s["before"] and s["held"] is None
        prev=s["after"]
        for key in ("cal","confirm","solo","held"):
            c=s[key]
            if not c:continue
            if c["passed"]:
                g=c["gates"]["temporal"];ch=c["changes"]["temporal"];a=c["dose"]["arms"]["temporal"]
                assert g["calibrated"] and ch["spike_changed"]>0 and ch["mesh_changed"]>0 and ch["role_lost"]==0 and a["active"]>0
                if key in ("cal","confirm"):assert c["comparable"] and g["gain"]>max(c["gates"][x]["gain"] for x in ("spread","pulse","late","shuffled")) and g["gain"]+1e-12>=c["gates"]["pullback"]["gain"]
    assert prev==r["final_digest"] and len(accepted)==r["admitted_updates"] and len(r["retention"])==max(0,len(accepted)-1)
    loaded=[Stable.from_state(s) for s in r["final_state"]]
    assert [s.digest() for s in loaded]==prev and sum(s.nbytes for s in loaded)==r["memory_bytes"]
    assert all(len(s.atoms)==len(accepted) for s in loaded)
    dose=0.;active=0;release=0;trace=0
    for p in r["panels"]:
        arms=tuple(p["rows"][0]["metrics"]);assert p["ticks"]==p["history"]+4*len(p["rows"])*len(arms)
        assert len(p["rows"])==len(p["sessions"])*HORIZON
        for i,s in enumerate(p["sessions"]):
            rows=p["rows"][i*HORIZON:(i+1)*HORIZON]
            assert [x["step"] for x in rows]==list(range(HORIZON)) and all((x["phase"],x["group"])==(s["phase"],s["group"]) for x in rows)
            assert tuple(s["costs"])==arms and all(len(a)==4 for a in s["costs"].values())
            if set(arms)==set(ARMS):
                for i in range(4):assert max(s["costs"][a][i]["offered_cap"] for a in ARMS[1:])-min(s["costs"][a][i]["offered_cap"] for a in ARMS[1:])<1e-12
            for arm,paths in s["costs"].items():
                for path in paths:
                    assert 0<=path["total_dose"]<=path["offered_cap"]+1e-6
                    assert math.isclose(sum(x["dose"] for x in path["per_atom"]),path["total_dose"],abs_tol=1e-9)
                    assert math.isclose(sum(x["dose"] for x in path["actions"]),path["total_dose"],abs_tol=1e-9)
                    records={(x["zone"],x["atom"]):[] for x in path["per_atom"]}
                    for x in path["actions"]:
                        records[(x["zone"],x["atom"])].append(x)
                        assert 0<=x["dose"]<=x["offered"]+1e-7 and x["max_constraint_error"]<1e-6
                        assert x["temporal_reachable"]>=x["one_tick_reachable"]
                        if x["dose"]:assert x["step"]<ACTION_TICKS and x["utility"]>0 and x["reason"]=="active"
                        if x["step"]>=ACTION_TICKS:assert x["dose"]==0;release+=1
                        if arm=="temporal":dose+=x["dose"];active+=int(x["dose"]>1e-10);trace+=x["trace_active"]
                    for x in path["per_atom"]:
                        q=records[(x["zone"],x["atom"])]
                        assert 0<=x["dose"]<=DOSE+1e-7 and abs(sum(y["dose"] for y in q)-x["dose"])<1e-9
                        assert [y["step"] for y in q]==sorted(set(y["step"] for y in q))
                        assert sum(y["dose"]>1e-10 for y in q)==x["calls"]
                        if q and q[0]["mode"]=="pulse":assert x["calls"]<=1
                        if q and q[0]["mode"]=="late":assert all(not y["dose"] or y["step"]==ACTION_TICKS-1 for y in q)
    return dict(valid=True,seed=r["seed"],ticks=r["actual_ticks"],proposals=sum(s["proposal_norm"]>1e-12 for s in r["stages"]),
        anchor_proposals=sum(s["anchor_norm"]>1e-12 for s in r["stages"]),cal_pass=sum(bool(s["cal"] and s["cal"]["passed"]) for s in r["stages"]),
        temporal_actions=active,temporal_dose=dose,temporal_trace_cells=trace,release_records=release,accepted=len(accepted),
        held_pass=sum(bool(s["held"] and s["held"]["passed"]) for s in r["stages"]),
        continual_exact_nonempty=bool(len(accepted)>=2 and all(x["exact_nonempty"] and x["prior_held_passed"] for x in r["retention"])),
        reasons=[s["reason"] for s in r["stages"]])
if __name__=="__main__":print(json.dumps(verify(json.loads(Path(sys.argv[1]).read_text())),allow_nan=False))
