"""RFC-10 paired mission-integrated acquisition and persistent context audit.

Independent hidden graph only for scenario generation, actual movement,
and evaluator; all learning/risk decisions use issued tickets and receipts.
"""
from collections import Counter
import argparse
import json
import sys
import numpy as np
from affordance_audit import dataset
from planning_audit import learn, tasks, measured, distances
from plasticity_audit import shifted_world
from predictive_affordance import AffordanceBank
from experience_acquisition import ExperienceSession, TicketRiskPlanner
from return_navigation import ReturnConstrainedSession
from context_memory import BalancedContextLearner
from mission_foraging import MissionForagingPlanner, PersistentContextLearner, OutcomeMemory
from recurrent_planning import EvidenceLedger, Feedback
from epistemic_audit import full_score, TOTAL, EXTRA, BUDGET

PILOT=(479,)
SEEDS=(521,577,619)
PHASES=("original","reversed","null","original_return","reversed_return")
MODES=("passive","route_only","forage","forage_calibrated","persistent_only","full","return09","return_calibrated")

def feedback_run(c,h,cue,ledger,ticket,start,goal,noise,tag,mode,quota,memory,snapshot):
    rng=np.random.default_rng(noise)
    mission=mode in ("route_only","forage","forage_calibrated","persistent_only","full")
    planner=(MissionForagingPlanner(c,ticket,snapshot,forage=mode not in ("route_only","persistent_only"),
                    calibrate=mode in ("forage_calibrated","full")) if mission else TicketRiskPlanner(c,ticket))
    returning=mode in ("return09","return_calibrated")
    cls=ReturnConstrainedSession if returning else ExperienceSession
    options=dict(predictive=True,max_tour_risk=snapshot.return_cap() if mode=="return_calibrated" else .95,min_nominal=.45,local_arbitration=False) if returning else {}
    session=cls(planner,ledger,measured(c,start,rng,tag+":start"),goal,ticket,
                mode="epistemic",rng=np.random.default_rng(noise+137),max_extra_attempts=quota,
                allow_probe=True,budget=BUDGET,max_attempts=TOTAL,max_energy=float(TOTAL),**options)
    all_keys=set();task_keys=set();experience_keys=set();blocked=Counter()
    def move(d,phase):
        q=d.request;k=q.source,q.relation;prev=ledger.edge(*k)
        assert q.source==session.node and q.scope==c.scope
        assert (q.kind=="probe" and prev is None) or (q.kind=="observed_step" and prev is not None and prev.status=="observed")
        actual=h[k];nxt=q.source if actual is None else actual
        blocked[phase]+=int(actual is None)
        before=ledger.version
        f=session.accept(Feedback(q.request_id,q.relation,q.source,"blocked" if actual is None else "traversed",
                                  measured(c,nxt,rng,tag+f":obs:{len(session.history)}")))
        assert ledger.version==before+1 and f.actual==nxt
        if phase=="task":task_keys.add(k)
        elif k not in all_keys:experience_keys.add(k)
        all_keys.add(k)
    for _ in range(TOTAL+1):
        before=ledger.version;d=session.decide();assert ledger.version==before
        if d.request is None:break
        assert session.decide().status=="awaiting_observation"
        move(d,"task")
    success=session.goal_attempts is not None;mission_attempts=len(session.history);mission_energy=session.energy;reason=d.status
    stop="not_started"
    if success and quota:
        for _ in range(EXTRA+1):
            before=ledger.version;d=session.explore();assert ledger.version==before
            if d.request is None:stop=d.status;break
            assert session.explore().status=="awaiting_observation"
            move(d,"experience")
    assert len(session.history)<=TOTAL and session.energy<=TOTAL+1e-10
    assert len(session.history)-mission_attempts<=quota
    assert session.goal_attempts==mission_attempts if success else session.goal_attempts is None
    assert session.expansions<=session.max_total_expansions and session.generated<=session.max_total_generated
    assert session.potential_scans<=session.max_total_potential_scans and session.integration_macs<=session.max_total_integration_macs
    result={"success":success,"reason":reason,"stop":stop,"attempts":len(session.history),"energy":session.energy,
            "mission_attempts":mission_attempts,"mission_energy":mission_energy,"mission_blocked":blocked["task"],
            "extra_attempts":len(session.history)-mission_attempts,"extra_energy":session.energy-mission_energy,
            "extra_blocked":blocked["experience"],"distinct":len(all_keys),"task_distinct":len(task_keys),
            "extra_distinct":len(experience_keys),"cells":len({(r,ticket.values[n,r].cell) for n,r in all_keys}),
            "final":session.node,"at_goal":bool(success and session.node==goal),
            "post_goal_unreachable":bool(success and goal not in distances(h,session.node)),
            "explored":len(session.history)>mission_attempts,"quota":quota,"expansions":session.expansions,
            "generated":session.generated,"potential_scans":session.potential_scans,"integration_macs":session.integration_macs,
            "frontier_scores":session.frontier_scores,"coverage_checks":session.coverage_checks}
    if returning:
        result.update({k:getattr(session,k) for k in ("tours","tours_returned","outward_probes","recovery_probes","redirects",
                      "reserve_rejections","return_scans","return_replans","return_fallbacks","max_reserved_energy","max_reserved_steps")})
        assert session.tours_returned<=session.tours
        lc=session.local_context_result
        if lc is not None:result.update(local_context=lc.status,local_rows=lc.rows,local_cells=lc.cells,local_compared=lc.compared,local_expert=lc.expert_id)
    if mission:
        result.update({k:getattr(planner,k) for k in ("switches","planned_extra","opportunities","scored","risk_rejections")})
        result["foraging_receipt_scans"]=planner.coverage_checks
        assert planner.planned_extra<=planner.extra_energy+1e-10
    result.update(memory.finish(session))
    result["return_cap"]=options.get("max_tour_risk",0.)
    return result


def run_seed(seed,worlds):
    m,u,f,b=learn(seed)
    train,n1=dataset(seed,9100,32,"rfc10-seed-fit",m,u,f,b)
    val,n2=dataset(seed,9200,16,"rfc10-seed-select",m,u,f,b)
    cal,n3=dataset(seed,9300,16,"rfc10-seed-cal",m,u,f,b)
    frozen=AffordanceBank.fit(b,train,val,cal)
    Ls={mode:(PersistentContextLearner if mode in ("persistent_only","full") else BalancedContextLearner)(b,frozen) for mode in MODES}
    memories={mode:OutcomeMemory() for mode in MODES}
    records=[]
    for pi,phase in enumerate(PHASES):
        for j in range(worlds):
            actual="reversed" if phase=="reversed_return" else phase
            c,h,cue,rng=shifted_world(seed,61000+pi*worlds+j,m,u,f,b,actual)
            a,z,opt=tasks(h,c.ids,None,rng,1)[0];noise=int(rng.integers(0,2**30));results={}
            for mode,L in Ls.items():
                quota=L.acquisition_quota(EXTRA) if mode in ("return09","return_calibrated") else 0
                ledger=EvidenceLedger(c);ticket=L.begin(c,ledger,cue)
                memo=memories[mode];snap=memo.begin(ticket,ledger)
                forecast=full_score(c,h,cue,None,b,frozen,ticket=ticket)
                rec=feedback_run(c,h,cue,ledger,ticket,a,z,noise,c.world+":task:"+mode,mode,quota,memo,snap)
                update=L.finish(ledger)
                assert update.rows==rec["distinct"]
                results[mode]={**rec,**forecast,"expert":ticket.snapshot.expert_id,"next":update.expert_after,
                               "reason_update":update.reason,"regime":update.regime,"fit_rows":update.fit_rows,
                               "candidate":update.candidate,"experts":len(L.experts),"context_recalls":L.context_recalls,
                               "context_births":L.context_births,"balanced_cells":L.last_balanced.cells if L.last_balanced else 0,
                               "protected":len(L.protected) if isinstance(L,PersistentContextLearner) else 0}
            records.append({"phase":phase,"j":j,"start":a,"goal":z,"oracle_steps":opt,**results})
        print(f"RFC-10 seed {seed} {phase}: {worlds} paired worlds complete",file=sys.stderr,flush=True)
    work={}
    for mode,L in Ls.items():
        w={k:getattr(L,k) for k in ("fit_calls","fit_rows","feature_calls","expert_scores","operator_macs",
                                 "context_births","context_recalls","context_switches","balance_dropped","fingerprint_ties")}
        if isinstance(L,PersistentContextLearner):
            w.update({k:getattr(L,k) for k in ("evictions","verified_evictions","protected_saves")})
        work[mode]=w
    return {"seed":seed,"seed_id":frozen.snapshot,"seed_observations":n1+n2+n3,"records":records,"work":work}


SUM_KEYS=("success","energy","mission_energy","attempts","mission_attempts","extra_attempts","extra_distinct","distinct","task_distinct",
          "at_goal","post_goal_unreachable","explored","tours","tours_returned","outward_probes","switches","opportunities","scored",
          "planned_extra","risk_rejections","risk_rows","risk_raw","risk_corrected","risk_calibrated","expansions","generated",
          "potential_scans","integration_macs","foraging_receipt_scans","cells","mission_blocked","return_cap")
def aggregate(r,l):
    a={k:sum(x.get(k,0) for x in r) for k in SUM_KEYS}
    a.update(brier=float(np.mean([x["brier"] for x in r])),late_brier=float(np.mean([x["brier"] for x in l])),
             late_deployment_brier=float(np.mean([x["deployment_brier"] for x in l])),late_coverage=float(np.mean([x["coverage"] for x in l])),
             active_worlds=sum(x["expert"] is not None for x in r),new_candidates=sum(x["candidate"] is not None for x in r),
             explored_and_returned=sum(x["explored"] and x["at_goal"] for x in r),
             protected_worlds=sum(x["protected"]>0 for x in r),
             labels_per_energy=a["distinct"]/max(1.,a["energy"]),
             risk_brier_raw=a["risk_raw"]/max(1,a["risk_rows"]),risk_brier_corrected=a["risk_corrected"]/max(1,a["risk_rows"]))
    return a


def summarize(trials):
    phases={}
    for phase in PHASES:
        rr=[r for t in trials for r in t["records"] if r["phase"]==phase]
        late=[r for r in rr if r["j"]>=max(x["j"] for x in rr)-7]
        phases[phase]={"worlds":len(rr),"policies":{mode:aggregate([x[mode] for x in rr],[x[mode] for x in late]) for mode in MODES}}
    rr=[r for t in trials for r in t["records"]]
    total={mode:aggregate([x[mode] for x in rr],[x[mode] for x in rr if x["j"]>=max(q["j"] for q in rr)-7]) for mode in MODES}
    return {"phases":phases,"total":total,"work":{mode:{k:sum(t["work"][mode][k] for t in trials) for k in trials[0]["work"][mode]} for mode in MODES}}


def validate_release(data):
    # Predeclared invariants and mechanism exercise, not universal superiority.
    assert [t["seed"] for t in data["trials"]]==list(SEEDS)
    assert all(len(t["records"])==len(PHASES)*48 for t in data["trials"])
    s=data["summary"]["total"]
    assert s["forage"]["switches"]>0 and s["full"]["risk_calibrated"]>0
    assert s["return09"]["explored"]>0 and s["return_calibrated"]["explored"]>0
    assert s["route_only"]["switches"]==s["persistent_only"]["switches"]==0
    assert all(s[m]["extra_attempts"]==0 for m in MODES if not m.startswith("return"))
    assert all(s[m]["success"]==s[m]["at_goal"] for m in MODES if not m.startswith("return"))


def run(worlds,seeds):
    trials=[run_seed(seed,worlds) for seed in seeds]
    return {"scope":"synthetic held-out paired traversal-only; return threshold heuristic; no native or safety guarantee",
            "numpy":np.__version__,"total_budget":TOTAL,"extra_budget":EXTRA,"summary":summarize(trials),"trials":trials}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out");p.add_argument("--worlds",type=int,default=48)
    p.add_argument("--seeds",type=int,default=None);p.add_argument("--pilot",action="store_true");a=p.parse_args()
    seeds=PILOT if a.pilot else SEEDS;n=a.seeds or len(seeds)
    if not 8<=a.worlds<=96 or not 1<=n<=len(seeds):raise ValueError("invalid bounded audit")
    data=run(a.worlds,seeds[:n])
    if not a.pilot and a.worlds==48 and n==len(SEEDS):validate_release(data)
    s=json.dumps(data,indent=2,sort_keys=True)
    if a.out:
        with open(a.out,"w") as f:f.write(s+"\n")
    else:print(s)
