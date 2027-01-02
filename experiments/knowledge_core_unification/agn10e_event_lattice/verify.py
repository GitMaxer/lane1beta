"""Independent scalar replay of private receipt constraints and export.

No native imports; verification cannot rerun the physical experiment.
It independently checks denominators, actual dose equality, gate and
selection arithmetic. Raw event data never enters the public export.
"""
from collections import Counter
import argparse,hashlib,json,math
from pathlib import Path

ARMS=("base","temporal","local_trace","no_trace","spread","pulse","pullback","metric")
TRAIN=(1,2);CHECK=(7,22);LEVELS=(.025,.05);SEEDS=(19603,19607)
TOL=3e-6
def close(a,b,tol=1e-10):return abs(a-b)<=tol
def mean(rows):return sum(rows)/len(rows)
def finite_tree(x):
    if isinstance(x,float):assert math.isfinite(x)
    elif isinstance(x,dict):
        for v in x.values():finite_tree(v)
    elif isinstance(x,list):
        for v in x:finite_tree(v)
def receipts(x):
    a={(r["zone"],r["atom"]):r["dose"] for r in x["per_atom"]}
    e={(r["zone"],r["atom"],r["step"]):r["dose"] for r in x["actions"]}
    assert len(a)==len(x["per_atom"]) and len(e)==len(x["actions"])
    return a,e
def matches(p,ref):
    controls=[x for x in ARMS[1:] if x!=ref]
    totals={x:Counter(pairs=0,exact=0,positive=0,exact_positive=0,max_event_error=0.,max_atom_error=0.) for x in controls}
    groups=[];active=0;positive_paths=0
    for s in p["sessions"]:
        all_exact=True;any_positive=False
        for i,x in enumerate(s["costs"][ref]):
            a,e=receipts(x);live=x["total_dose"]>TOL
            any_positive|=live;positive_paths+=int(live)
            for k in controls:
                y=s["costs"][k][i];b,f=receipts(y)
                assert a.keys()==b.keys()
                atom=max((abs(a[h]-b[h]) for h in a),default=0.)
                event=max((abs(e.get(h,0)-f.get(h,0)) for h in e.keys()|f.keys()),default=0.)
                exact=max(atom,abs(x["total_dose"]-y["total_dose"]))<=TOL and (ref=="pulse" or k=="pulse" or event<=TOL)
                positive=min(x["total_dose"],y["total_dose"])>TOL
                t=totals[k];t["pairs"]+=1;t["exact"]+=int(exact);t["positive"]+=int(positive);t["exact_positive"]+=int(exact and positive)
                t["max_atom_error"]=max(t["max_atom_error"],atom);t["max_event_error"]=max(t["max_event_error"],event)
                all_exact&=exact
        active+=int(any_positive)
        if all_exact and any_positive:groups.append(s["phase"])
    return dict(arms={k:dict(v) for k,v in totals.items()},active_groups=active,matched_groups=len(groups),
        positive_paths=positive_paths,phases=len(set(groups)),all_exact=bool(active and all(x["exact"]==x["pairs"] for x in totals.values())))

def gate(p,a):
    rows=p["rows"];d=[r["metrics"][a]["mean_score"]-r["metrics"]["base"]["mean_score"] for r in rows]
    pos=len({r["phase"] for r,v in zip(rows,d) if v>1e-12})
    retained=sum(r["context_retention"][a][0] for r in rows);total=sum(r["context_retention"][a][1] for r in rows)
    avg=lambda k,arm:mean([r["metrics"][arm][k] for r in rows])
    l0,l1=avg("load","base"),avg("load",a);d0,d1=avg("atp_drop","base"),avg("atp_drop",a)
    metabolic=l1<=l0*1.03+1e-6 and d1<=max(0.,d0)*1.03+2e-5
    g=mean(d)
    return dict(gain=g,positive_phases=pos,context_retained=retained,context_available=total,metabolic_ok=metabolic,
        calibrated=bool(g>1e-12 and pos>=2 and total>0 and retained==total and metabolic),
        role_lost=sum(r["role_guard"][a]["role_lost"] for r in rows),
        spike_changed=sum(r["retention"][a]["total"]-r["retention"][a]["spike_exact"] for r in rows),
        mesh_changed=sum(r["retention"][a]["total"]-r["retention"][a]["mesh_exact"] for r in rows),
        distinct=sum(x["bits"]>0 for r in rows for x in r["metrics"][a]["pairs"]),
        mean_load=l1,mean_atp_drop=d1,physical_ns=sum(r["metrics"][a]["physical_ns"] for r in rows),
        tangent_math_ns=sum(r["metrics"][a]["tangent_math_ns"] for r in rows))

def metric_advantage(p):
    d=matches(p,"pullback")["arms"]["metric"];m=gate(p,"metric");g=gate(p,"pullback")
    return d["exact"]==d["pairs"] and d["exact_positive"]>0 and m["calibrated"] and not m["role_lost"] and m["gain"]>g["gain"]+1e-12

def audit_panel(p,quantum,expected_arms,phases,groups):
    arms=tuple(p["rows"][0]["metrics"])
    assert arms==expected_arms and p["history"]==max(phases)
    assert [(s["phase"],s["group"]) for s in p["sessions"]]==[(ph,g) for ph in phases for g in range(groups)]
    assert p["ticks"]==p["history"]+4*len(p["rows"])*len(arms)
    assert p["checks"]["background_equal"]<=p["checks"]["common_noise"]
    if len(arms)>1:assert p["checks"]["first_matched"]>0 and p["checks"]["common_noise"]>0
    assert len(p["rows"])==6*len(p["sessions"]) and p["predictor_slots"]>0 and p["max_realized_margin_error"]<2e-4
    stats={a:Counter() for a in arms};why={a:Counter() for a in arms}
    for i,s in enumerate(p["sessions"]):
        rows=p["rows"][i*6:(i+1)*6]
        assert [x["step"] for x in rows]==list(range(6)) and all((x["phase"],x["group"])==(s["phase"],s["group"]) for x in rows)
        assert tuple(s["costs"])==arms and all(len(v)==4 for v in s["costs"].values())
        for j in range(4):
            assert len({s["costs"][a][j]["offered_cap"] for a in arms if a!="base"})<=1
        for arm,paths in s["costs"].items():
            for path in paths:
                a,e=receipts(path);assert close(sum(a.values()),path["total_dose"]) and close(sum(e.values()),path["total_dose"])
                assert 0<=path["total_dose"]<=path["offered_cap"]+1e-7
                assert 0<=path["offered_cap"]<=3.2+1e-7
                if arm=="base":assert path["offered_cap"]==0 and not path["actions"]
                assert len(a)==(0 if arm=="base" else 4)
                positive=[x for x in path["actions"] if x["dose"]>1e-10]
                if arm.startswith("probe"):
                    assert len(positive)<=1 and all(x["zone"]==int(arm[5:]) for x in positive)
                for rec in path["per_atom"]:
                    rr=[x for x in path["actions"] if (x["zone"],x["atom"])==(rec["zone"],rec["atom"])]
                    assert 0<=rec["zone"]<4 and rec["atom"]==0 and rec["target"] is None
                    assert 0<=rec["dose"]<=.8+1e-7 and close(sum(x["dose"] for x in rr),rec["dose"])
                    assert [x["step"] for x in rr]==sorted(set(x["step"] for x in rr))
                    assert sum(x["dose"]>1e-10 for x in rr)==rec["calls"]<= (1 if arm=="pulse" or arm.startswith("probe") else 2)
                    for k,x in enumerate(rr):
                        assert x["mode"]==arm and x["guard_updated"] and x["step"] in range(6)
                        assert x["predecessor"]==(rr[k-1]["step"] if k else -2)
                        assert x["elapsed_ticks"]==(x["step"]-rr[k-1]["step"] if k else 0)
                        assert 0<=x["risk_debit"] and 0<=x["remote_risk_debit"] and 0<=x["settled_unmet"]<=64
                        assert x["max_constraint_error"]<1e-6 and x["temporal_reachable"]==x["one_tick_reachable"]
                        assert x["trace_active"]==(x["eligible"] if x["trace_enabled"] else 0)
                        assert x["trace_enabled"]==(arm in ("temporal","local_trace","pullback","metric"))
                        if x["trace_active"]:assert x["response_norm"]>1e-10 and x["role_cosine"]>.8 and 0<x["elapsed_ticks"]<=3
                        if x["graph_used"]:
                            assert arm in ("temporal","pullback","metric") and x["response_norm"]>1e-10 and x["target"]>=x["graph_used"]
                            assert any(y["zone"]!=x["zone"] and 1<=x["step"]-y["step"]<=3 for y in positive)
                        target=quantum*(2 if arm=="pulse" else 1)
                        assert x["target_dose"] in (0.,target)
                        assert x["matched"]==(x["target_dose"]==0. or x["dose"]>0)
                        if x["dose"]:
                            assert x["step"]<4 and x["response_norm"]>1e-10 and x["target"]>0 and x["utility"]>1e-10 and x["reason"]=="active"
                            assert close(x["dose"],target,TOL)
                        if x["step"]>=4:assert x["dose"]==0 and x["reason"]=="release"
                        if x["reason"]=="zero_response":assert x["dose"]==0
                        if not x["dose"]:assert x["risk_debit"]==x["remote_risk_debit"]==0
                        st=stats[arm];st["events"]+=1;st["positive"]+=int(x["dose"]>0);st["dose"]+=x["dose"]
                        st["trace_cells"]+=x["trace_active"];st["graph_cells"]+=x["graph_used"]
                        st["active_trace_cells"]+=x["trace_active"] if x["dose"] else 0
                        st["active_graph_cells"]+=x["graph_used"] if x["dose"] else 0
                        st["local_risk"]+=x["risk_debit"];st["remote_risk"]+=x["remote_risk_debit"]
                        why[arm][x["reason"]]+=1
    return dict(ticks=p["ticks"],history=p["history"],checks=p["checks"],predictor_slots=p["predictor_slots"],
                arm_events={a:dict(stats[a],reasons=dict(why[a])) for a in arms})

def verify(r):
    finite_tree(r)
    assert r["version"]=="AGN10E-joint-event-lattice-v1" and r["seed"] in SEEDS and r["complete"] is True and r["rollback"] is True
    assert (r["columns"],r["neurons"],r["device"])==(4,64,"cpu") and (r["horizon"],r["action_ticks"],r["dose_cap"])==(6,4,.8)
    assert r["native_weight_writes"]==r["admitted_updates"]==0
    p=r["panels"];assert len(p)==9+int(bool(r["cal"]["passed"]))
    assert [x["stage"] for x in p[:9]]==["agn10-fitA"]+["agn10e-fit-isolated"]*4+["agn10e-fit-lattice-train"]*2+["agn10e-fit-lattice-check","agn10e-cal-A"]
    assert r["max_realized_margin_error"]==max(x["max_realized_margin_error"] for x in p)<2e-4
    assert r["actual_ticks"]==sum(x["ticks"] for x in p) and r["realized_margin_slots"]==sum(x["predictor_slots"] for x in p)
    summary=[audit_panel(p[0],.025,("base",),(1,2,7,22,55,89),2)]
    probes=("base","probe0","probe1","probe2","probe3")
    for x,ph in zip(p[1:5],TRAIN+CHECK):summary.append(audit_panel(x,.10,probes,(ph,),1))
    pulses=sum(s["arm_events"][a].get("positive",0) for s in summary[1:5] for a in probes[1:])
    assert pulses==r["graph"]["isolated_pulses"] and r["graph"]["qualified_signed_cells"]<=r["graph"]["observed_signed_cells"]
    exposure=Counter(remote_events=0,remote_nonzero_response=0,remote_exact_zero=0,remote_acquired_zero_map=0)
    acquired={e["zone"]:e["selected_norm"] for e in r["acquisition"]["evidence"]}
    for panel in p[1:5]:
        for session in panel["sessions"]:
            for arm in probes[1:]:
                for path in session["costs"][arm]:
                    for pulse in (x for x in path["actions"] if x["dose"]>0):
                        for event in path["actions"]:
                            if event["zone"]==pulse["zone"] or not 1<=event["step"]-pulse["step"]<=3:continue
                            exposure["remote_events"]+=1
                            exposure["remote_nonzero_response"]+=int(event["response_norm"]>1e-10)
                            exposure["remote_exact_zero"]+=int(event["response_norm"]==0.)
                            exposure["remote_acquired_zero_map"]+=int(acquired[event["zone"]]==0.)
    for x,l in zip(p[5:7],LEVELS):summary.append(audit_panel(x,l,ARMS,TRAIN,1))
    m=[matches(x,"temporal") for x in p[5:7]]
    def rank(i):return (m[i]["matched_groups"],int(m[i]["all_exact"]),sum(x["exact_positive"] for x in m[i]["arms"].values()),-LEVELS[i])
    i=max(range(2),key=rank);chosen=LEVELS[i]
    assert chosen==r["fit"]["chosen"] and all(x==y["match"] for x,y in zip(m,r["fit"]["train"]))
    summary.append(audit_panel(p[7],chosen,ARMS,CHECK,1))
    operator="metric" if metric_advantage(p[5+i]) and metric_advantage(p[7]) else "pullback"
    assert operator==r["fit"]["operator"]
    train=matches(p[5+i],operator);check=matches(p[7],"metric" if operator=="metric" else "temporal")
    assert train==r["fit"]["selected_train"]["match"] and check==r["fit"]["validation"]["match"]
    ok=train["all_exact"] and train["phases"]>=2 and check["all_exact"] and check["phases"]>=2
    assert ok==r["fit"]["qualified"]
    summary.append(audit_panel(p[8],chosen,ARMS,(3,13,34,61),1))
    def eval_panel(panel,v):
        mm=matches(panel,"temporal");gates={a:gate(panel,a) for a in ARMS};t=gates["temporal"]
        assert mm==v["actual_match"] and v["operator"]==operator and v["fit_ok"]==ok
        for a in ARMS[1:]:
            g=gates[a];assert close(g["gain"],v["gates"][a]["gain"]) and g["calibrated"]==v["gates"][a]["calibrated"]
            assert g["role_lost"]==v["changes"][a]["role_lost"]
        passed=bool(ok and mm["all_exact"] and mm["phases"]>=2 and t["calibrated"] and t["distinct"]>0 and
                    t["spike_changed"]>0 and t["mesh_changed"]>0 and not t["role_lost"] and
                    t["gain"]>max(gates[a]["gain"] for a in ARMS[1:] if a not in ("temporal",operator))+1e-12)
        assert v["passed"]==passed
        return dict(passed=passed,match=mm,arms=gates)
    cal=eval_panel(p[8],r["cal"])
    assert bool(r["confirm"] is not None)==cal["passed"]
    confirm=None
    if cal["passed"]:
        # Confirm groups/phases are preregistered in native_distribution.
        assert p[9]["stage"]=="agn10e-confirm-A"
        ph=tuple(sorted({s["phase"] for s in p[9]["sessions"]}));groups=len({s["group"] for s in p[9]["sessions"]})
        summary.append(audit_panel(p[9],chosen,ARMS,ph,groups));confirm=eval_panel(p[9],r["confirm"])
    return dict(valid=True,seed=r["seed"],actual_ticks=r["actual_ticks"],scope=r["scope"],admitted_updates=0,native_weight_writes=0,
        rollback=True,torch_version=r["torch_version"],numpy_version=r["numpy_version"],elapsed_seconds=r["elapsed_seconds"],
        realized_margin_slots=r["realized_margin_slots"],max_realized_margin_error=r["max_realized_margin_error"],
        acquisition_active_zones=r["acquisition"]["active_zones"],graph=r["graph"],probe_exposure=dict(exposure),fit=r["fit"],cal=cal,confirm=confirm,
        panel_aggregates=[dict(stage=x["stage"],**a) for x,a in zip(p,summary)])

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("receipt",type=Path);p.add_argument("--out",type=Path)
    a=p.parse_args();raw=a.receipt.read_bytes();s=verify(json.loads(raw));s["receipt_sha256"]=hashlib.sha256(raw).hexdigest()
    if a.out:a.out.write_text(json.dumps(s,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:s[k] for k in ("valid","seed","actual_ticks","admitted_updates","rollback","realized_margin_slots")}))
