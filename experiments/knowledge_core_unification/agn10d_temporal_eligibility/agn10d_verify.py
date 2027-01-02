"""Independent AGN10D scalar receipt verification. No native runtime imports."""
import json,sys,math
from pathlib import Path
from agn10b_transport import Stable
from agn10c_temporal import HORIZON,ACTION_TICKS,DOSE
from agn10d_eligibility import ARMS,MATCH_TOL,matched_receipt,atom_targets

def verify(r):
    assert r["version"]=="AGN10D-event-indexed-v1" and r["rollback"] and r["native_weight_writes"]==0
    assert r["horizon"]==HORIZON and r["action_ticks"]==ACTION_TICKS and r["dose_cap"]==DOSE
    assert r["actual_ticks"]==sum(p["ticks"] for p in r["panels"])>0
    assert r["realized_margin_slots"]==sum(p["predictor_slots"] for p in r["panels"])>0 and r["max_realized_margin_error"]<2e-4
    prev=[Stable(r["neurons"]).digest() for _ in range(r["columns"])];accepted=[]
    for s in r["stages"]:
        assert s["before"]==prev
        assert (s["cal"] is not None)==(s["proposal_norm"]>1e-12)
        assert (s["confirm"] is not None)==bool(s["cal"] and s["cal"]["passed"])
        if s["solo"] is not None:assert s["confirm"]["passed"] and all(w["capacity_ok"] for w in s["witness"])
        if s["reach_fit"] is not None:
            f=s["reach_fit"]
            assert set(f["training_phases"]).isdisjoint(f["validation_phases"])
            assert 0<=f["scale"]<=1 and (f["accepted"] or f["scale"]==0.)
            if f["accepted"]:assert f["train_cells"]>=8 and f["validation_cells"]>=8 and f["validation_fraction"]>=.8 and all(f["phase_counts"].values())
        assert (s["reach_fit"] is not None)==(s["proposal_norm"]>1e-12)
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
                if key in ("cal","confirm"):
                    d=c["actual_dose_match"];assert d["all_critical_pairs_matched"] and d["phases"]>=2
                    assert c["comparable"] and g["gain"]>max(c["gates"][x]["gain"] for x in ("spread","pulse","late","shuffled","no_trace")) and g["gain"]+1e-12>=c["gates"]["pullback"]["gain"]
    assert prev==r["final_digest"] and len(accepted)==r["admitted_updates"] and len(r["retention"])==max(0,len(accepted)-1)
    loaded=[Stable.from_state(s) for s in r["final_state"]]
    assert [s.digest() for s in loaded]==prev and sum(s.nbytes for s in loaded)==r["memory_bytes"]
    assert all(len(s.atoms)==len(accepted) for s in loaded)
    assert r["stable_reach_scales"]==[s["reach_fit"]["scale"] for s in r["stages"] if s["accepted"]]
    dose=0.;active=0;release=0;trace=0;gap_trace=0;matched=0;positive=0;risk_debit=0.;risk_veto=0
    for p in r["panels"]:
        arms=tuple(p["rows"][0]["metrics"]);assert p["ticks"]==p["history"]+4*len(p["rows"])*len(arms)
        assert len(p["rows"])==len(p["sessions"])*HORIZON
        for i,s in enumerate(p["sessions"]):
            rows=p["rows"][i*HORIZON:(i+1)*HORIZON]
            assert [x["step"] for x in rows]==list(range(HORIZON)) and all((x["phase"],x["group"])==(s["phase"],s["group"]) for x in rows)
            assert tuple(s["costs"])==arms and all(len(a)==4 for a in s["costs"].values())
            if set(arms)==set(ARMS):
                for i in range(4):assert max(s["costs"][a][i]["offered_cap"] for a in ARMS[1:])-min(s["costs"][a][i]["offered_cap"] for a in ARMS[1:])<1e-12
            if set(arms)==set(ARMS):
                for i,ref in enumerate(s["costs"]["temporal"]):
                    targets=atom_targets(ref)
                    for arm in ARMS[2:]:
                        x=s["costs"][arm][i]
                        assert all(abs(a["target"]-targets[(a["zone"],a["atom"])])<1e-10 for a in x["per_atom"])
                        match=matched_receipt(ref,x);positive+=int(match["positive"]);matched+=int(match["positive"] and match["exact"])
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
                        assert 0<=x["risk_debit"] and 0<=x["reach_scale"]<=1 and 0<=x["settled_unmet"]<=r["neurons"]
                        assert x["trace_active"]==(x["eligible"] if x["trace_enabled"] else 0)
                        if x["trace_active"]:assert x["response_norm"]>1e-10 and x["role_cosine"]>.80 and 0<x["elapsed_ticks"]<=3 and x["support_compatible"]>=x["trace_active"]
                        if arm=="no_trace" and x["mode"]=="no_trace":assert x["trace_active"]==0 and not x["trace_enabled"]
                        if x["dose"]:assert x["step"]<ACTION_TICKS and x["utility"]>0 and x["reason"]=="active"
                        if x["step"]>=ACTION_TICKS:assert x["dose"]==0;release+=1
                        if arm=="temporal":
                            dose+=x["dose"];active+=int(x["dose"]>1e-10);trace+=x["trace_active"]
                            gap_trace+=x["trace_active"] if x["elapsed_ticks"]>1 else 0
                            risk_debit+=x["risk_debit"];risk_veto+=int(x["reason"]=="trajectory_risk")
                    for x in path["per_atom"]:
                        q=records[(x["zone"],x["atom"])]
                        assert 0<=x["dose"]<=DOSE+1e-7 and abs(sum(y["dose"] for y in q)-x["dose"])<1e-9
                        assert [y["step"] for y in q]==sorted(set(y["step"] for y in q))
                        assert x["target"] is None or x["dose"]<=x["target"]+MATCH_TOL
                        for j,y in enumerate(q):
                            assert y["predecessor"]==(q[j-1]["step"] if j else -2)
                            assert y["elapsed_ticks"]==(y["step"]-q[j-1]["step"] if j else 0)
                        assert sum(y["dose"]>1e-10 for y in q)==x["calls"]
                        if q and q[0]["mode"]=="pulse":assert x["calls"]<=1
                        if q and q[0]["mode"]=="late":assert all(not y["dose"] or y["step"]==ACTION_TICKS-1 for y in q)
    return dict(valid=True,seed=r["seed"],ticks=r["actual_ticks"],proposals=sum(s["proposal_norm"]>1e-12 for s in r["stages"]),
        anchor_proposals=sum(s["anchor_norm"]>1e-12 for s in r["stages"]),cal_pass=sum(bool(s["cal"] and s["cal"]["passed"]) for s in r["stages"]),
        temporal_actions=active,temporal_dose=dose,temporal_trace_cells=trace,gap_trace_cells=gap_trace,actual_matched_positive=matched,actual_positive_pairs=positive,
        risk_debit=risk_debit,risk_veto=risk_veto,release_records=release,accepted=len(accepted),
        held_pass=sum(bool(s["held"] and s["held"]["passed"]) for s in r["stages"]),
        continual_exact_nonempty=bool(len(accepted)>=2 and all(x["exact_nonempty"] and x["prior_held_passed"] for x in r["retention"])),
        reasons=[s["reason"] for s in r["stages"]])
if __name__=="__main__":print(json.dumps(verify(json.loads(Path(sys.argv[1]).read_text())),allow_nan=False))
