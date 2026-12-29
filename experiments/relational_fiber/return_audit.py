"""RFC-09 paired held-out return and evidence-balanced memory stress test.

Learners see only real contiguous traversal receipts, never hidden graph
labels or phase IDs. Hidden graph is restricted to task selection, physical
feedback and an external full-graph evaluator. No local/remote sensor.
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
from epistemic_geometry import EpistemicLearner
from experience_acquisition import ExperienceSession, TicketRiskPlanner
from return_navigation import ReturnConstrainedSession
from context_memory import BalancedContextLearner
from recurrent_planning import EvidenceLedger, Feedback
from epistemic_audit import full_score, TOTAL, EXTRA, BUDGET

PILOT=(251,277)
SEEDS=(307,359,401,443)
PHASES=("original","reversed","null","original_return","reversed_return")
MODES=("passive08","adaptive08","witnessed","predictive","balanced_passive","balanced_adaptive","balanced_return","balanced_local_return")


def feedback_run(c,h,cue,ledger,ticket,start,goal,noise,tag,mode,quota):
    rng=np.random.default_rng(noise);planner=TicketRiskPlanner(c,ticket)
    returning=mode in ("witnessed","predictive","balanced_return","balanced_local_return")
    cls=ReturnConstrainedSession if returning else ExperienceSession
    options=dict(predictive=mode!="witnessed",max_tour_risk=.95,min_nominal=.45,local_arbitration=mode=="balanced_local_return") if returning else {}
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
    return result


def run_seed(seed,worlds):
    m,u,f,b=learn(seed)
    train,n1=dataset(seed,8100,32,"rfc09-seed-fit",m,u,f,b)
    val,n2=dataset(seed,8200,16,"rfc09-seed-select",m,u,f,b)
    cal,n3=dataset(seed,8300,16,"rfc09-seed-cal",m,u,f,b)
    frozen=AffordanceBank.fit(b,train,val,cal)
    Ls={mode:(BalancedContextLearner if mode.startswith("balanced") else EpistemicLearner)(b,frozen) for mode in MODES}
    records=[]
    for pi,phase in enumerate(PHASES):
        for j in range(worlds):
            actual_phase="reversed" if phase=="reversed_return" else phase
            c,h,cue,rng=shifted_world(seed,51000+pi*worlds+j,m,u,f,b,actual_phase)
            a,z,opt=tasks(h,c.ids,None,rng,1)[0];noise=int(rng.integers(0,2**30));results={}
            for mode,L in Ls.items():
                quota=0 if mode.endswith("passive") or mode=="passive08" else L.acquisition_quota(EXTRA)
                ledger=EvidenceLedger(c);ticket=L.begin(c,ledger,cue)
                forecast=full_score(c,h,cue,None,b,frozen,ticket=ticket)
                rec=feedback_run(c,h,cue,ledger,ticket,a,z,noise,c.world+":task:"+mode,mode,quota)
                update=L.finish(ledger)
                assert update.rows==rec["distinct"]
                results[mode]={**rec,**forecast,"expert":ticket.snapshot.expert_id,"next":update.expert_after,
                               "reason_update":update.reason,"regime":update.regime,"fit_rows":update.fit_rows,
                               "candidate":update.candidate,"experts":len(L.experts)}
                if isinstance(L,BalancedContextLearner):
                    results[mode].update(context_recalls=L.context_recalls,context_births=L.context_births,
                                         context_switches=L.context_switches,balanced_cells=L.last_balanced.cells if L.last_balanced else 0,
                                         balance_dropped=L.balance_dropped)
            records.append({"phase":phase,"j":j,"start":a,"goal":z,"oracle_steps":opt,**results})
    work={}
    for mode,L in Ls.items():
        w={k:getattr(L,k) for k in ("fit_calls","fit_rows","feature_calls","expert_scores","operator_macs")}
        if isinstance(L,BalancedContextLearner):
            w.update({k:getattr(L,k) for k in ("context_births","context_recalls","context_switches","balance_dropped","fingerprint_ties")})
        work[mode]=w
    return {"seed":seed,"seed_id":frozen.snapshot,"seed_observations":n1+n2+n3,"records":records,"work":work}


def summarize(trials):
    phases={}
    for phase in PHASES:
        rr=[r for t in trials for r in t["records"] if r["phase"]==phase]
        late=[r for r in rr if r["j"]>=max(x["j"] for x in rr)-7]
        phases[phase]={"worlds":len(rr),"policies":{}}
        for mode in MODES:
            r=[x[mode] for x in rr];l=[x[mode] for x in late]
            agg={k:sum(x.get(k,0) for x in r) for k in ("success","energy","mission_attempts","extra_attempts","extra_distinct","distinct","at_goal","post_goal_unreachable","explored",
                "tours","tours_returned","outward_probes","recovery_probes","redirects","reserve_rejections","return_scans","return_replans","return_fallbacks",
                "expansions","generated","potential_scans","integration_macs","frontier_scores","coverage_checks")}
            agg.update(brier=float(np.mean([x["brier"] for x in r])),late_brier=float(np.mean([x["brier"] for x in l])),
                       late_deployment_brier=float(np.mean([x["deployment_brier"] for x in l])),late_coverage=float(np.mean([x["coverage"] for x in l])),
                       active_worlds=sum(x["expert"] is not None for x in r),new_candidates=sum(x["candidate"] is not None for x in r),
                       active_null_early=sum(x["expert"] is not None for x in r) if phase=="null" else 0)
            agg["local_hypotheses"]=sum(x.get("local_context")=="local_hypothesis" for x in r)
            agg["local_abstains"]=sum(x.get("local_context")=="local_abstain" for x in r)
            agg["explored_and_returned"]=sum(x["explored"] and x["at_goal"] for x in r)
            agg["seed_used"]=sum(q[mode]["expert"]==t["seed_id"] for t in trials for q in t["records"] if q["phase"]==phase)
            phases[phase]["policies"][mode]=agg
    work={mode:{k:sum(t["work"][mode][k] for t in trials) for k in trials[0]["work"][mode]} for mode in MODES}
    return {"phases":phases,"work":work,"seed_observations":sum(t["seed_observations"] for t in trials)}


def run(worlds,seeds):
    trials=[]
    for seed in seeds:
        trials.append(run_seed(seed,worlds))
        print(f"RFC-09 seed {seed}: {len(PHASES)*worlds} paired worlds complete",file=sys.stderr,flush=True)
    return {"scope":"synthetic traversal-only, post-goal return constraints are conditional not guaranteed; independent evaluator; no hidden regime or native claims",
            "numpy":np.__version__,"total_budget":TOTAL,"extra_budget":EXTRA,"summary":summarize(trials),"trials":trials}


def validate_release(data):
    """Broad paired regression gates, fixed after exploratory seed 251.

    Risk comparison conditions on actually explored episodes, not just
    mission successes. Do NOT assert universal safety, equal exploration
    distributions, or superiority of balanced/local memory on every phase.
    """
    assert [t["seed"] for t in data["trials"]]==list(SEEDS)
    assert all(len(t["records"])==len(PHASES)*48 for t in data["trials"])
    p=data["summary"]["phases"]
    def total(mode,k):return sum(v["policies"][mode][k] for v in p.values())
    def rate(mode,k):
        n=total(mode,"explored");assert n>0
        return total(mode,k)/n
    for mode,base in (("witnessed","adaptive08"),("predictive","adaptive08"),("balanced_return","balanced_adaptive")):
        assert rate(mode,"post_goal_unreachable")<rate(base,"post_goal_unreachable")
        assert rate(mode,"explored_and_returned")>rate(base,"explored_and_returned")
        assert total(mode,"tours_returned")>0
    assert total("predictive","extra_distinct")>total("witnessed","extra_distinct")
    assert data["summary"]["work"]["balanced_adaptive"]["context_births"]>0


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out");p.add_argument("--worlds",type=int,default=48)
    p.add_argument("--seeds",type=int,default=len(SEEDS));p.add_argument("--pilot",action="store_true");a=p.parse_args()
    seeds=PILOT if a.pilot else SEEDS
    if not 8<=a.worlds<=96 or not 1<=a.seeds<=len(seeds):raise ValueError("invalid bounded audit")
    data=run(a.worlds,seeds[:a.seeds])
    if not a.pilot and a.worlds==48 and a.seeds==len(SEEDS):validate_release(data)
    s=json.dumps(data,indent=2,sort_keys=True)
    if a.out:
        with open(a.out,"w") as f:f.write(s+"\n")
    else:print(s)
