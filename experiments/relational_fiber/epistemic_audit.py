"""RFC-08 paired autonomous experience stream, no remote training labels.

Independent evaluator knows full graph only to sample reachable goals and
score pre-issued probabilities. All training and recall decisions use
actual requested movement from the initial state, not evaluator labels.
"""
from collections import Counter
import argparse
import json
import sys
import numpy as np

from affordance_audit import dataset
from planning_audit import learn, episode, tasks, measured, distances
from plasticity_audit import shifted_world
from predictive_affordance import AffordanceBank, AffordancePlanner
from continual_affordance import ContinualAffordance
from epistemic_geometry import EpistemicLearner
from experience_acquisition import ExperienceSession, TicketRiskPlanner
from recurrent_planning import EvidenceLedger, Feedback, SearchBudget

SEEDS=(97,121,171,211,239)
PHASES=("original","reversed","null","original_return")
MODES=("passive","uniform","novelty","epistemic","adaptive")
TOTAL=24
EXTRA=12
BUDGET=SearchBudget(max_steps=20,max_unknown=20,max_expansions=512,
                    max_generated=2048,max_potential_scans=4096,
                    max_integration_macs=100_000,max_energy=TOTAL)


def feedback_run(c,h,cue,ledger,ticket,start,goal,noise,tag,mode,quota):
    """Mission then optional physical exploration with one continuity chain."""
    rng=np.random.default_rng(noise);planner=TicketRiskPlanner(c,ticket)
    session=ExperienceSession(planner,ledger,measured(c,start,rng,tag+":start"),goal,ticket,
                              mode="uniform" if mode=="passive" else "epistemic" if mode=="adaptive" else mode,rng=np.random.default_rng(noise+137),
                              max_extra_attempts=quota,
                              allow_probe=True,budget=BUDGET,max_attempts=TOTAL,max_energy=float(TOTAL))
    task_blocked=experience_blocked=0;task_keys=set();all_keys=set();experience_keys=set()
    def move(d,phase):
        nonlocal task_blocked,experience_blocked
        q=d.request;key=q.source,q.relation;prev=ledger.edge(*key)
        assert q.source==session.node and q.scope==c.scope
        assert (q.kind=="probe" and prev is None) or (q.kind=="observed_step" and prev is not None and prev.status=="observed")
        actual=h[key];nxt=q.source if actual is None else actual
        blocked=actual is None
        before=ledger.version
        f=session.accept(Feedback(q.request_id,q.relation,q.source,"blocked" if blocked else "traversed",
                                  measured(c,nxt,rng,tag+f":obs:{len(session.history)}")))
        assert ledger.version==before+1 and f.actual==nxt
        if phase=="task":task_blocked+=int(blocked);task_keys.add(key)
        else:
            experience_blocked+=int(blocked)
            if key not in all_keys:experience_keys.add(key)
        all_keys.add(key)
    for _ in range(TOTAL+1):
        before=ledger.version;d=session.decide();assert ledger.version==before
        if d.request is None:break
        assert session.decide().status=="awaiting_observation"
        move(d,"task")
    success=session.goal_attempts is not None
    mission_attempts=len(session.history);mission_energy=session.energy;reason=d.status
    if success and mode!="passive":
        for _ in range(EXTRA+1):
            before=ledger.version;d=session.explore();assert ledger.version==before
            if d.request is None:break
            assert session.explore().status=="awaiting_observation"
            move(d,"experience")
    assert len(session.history)<=TOTAL and session.energy<=TOTAL+1e-10
    assert len(session.history)-mission_attempts<=quota
    assert session.goal_attempts==mission_attempts if success else session.goal_attempts is None
    observed_cells={(r,ticket.values[n,r].cell) for n,r in all_keys}
    return {"success":success,"mission_attempts":mission_attempts,"mission_energy":mission_energy,
            "mission_blocked":task_blocked,"reason":reason,"attempts":len(session.history),"energy":session.energy,
            "extra_attempts":len(session.history)-mission_attempts,"extra_energy":session.energy-mission_energy,
            "extra_blocked":experience_blocked,"distinct":len(all_keys),"task_distinct":len(task_keys),
            "extra_distinct":len(experience_keys),"cells":len(observed_cells),
            "experience_expansions":session.experience_expansions,"experience_generated":session.experience_generated,
            "frontier_scores":session.frontier_scores,"coverage_checks":session.coverage_checks,
            "total_expansions":session.expansions,"total_generated":session.generated,
            "integration_macs":session.integration_macs,"choices":len(session.choices),
            "choices_info":sum(q.information for q in session.choices),"final":session.node,
            "quota":quota,"post_goal_unreachable":bool(success and goal not in distances(h,session.node))}


def full_score(c,h,cue,model,bank,seed,*,ticket=None):
    """External evaluator of all action nominal labels; never trains learner."""
    rows=[];deploy=[];prior=[];coverage=0
    for k,p in c.proposals.items():
        n,r=k;target="nominal" if p.target is not None else "available"
        y=int(h[k] is not None and (target=="available" or h[k]==p.target))
        initial=seed.heads.get((r,target));common=initial.prior if initial else .5
        if ticket is not None:
            e=ticket.snapshot.expert_id
            q=ticket.predictions[e][k][target] if e is not None else None
            dyn=ticket.priors.get((r,target),.5)
            v=None if q is None else q.probability
        else:
            q=model.predict(bank,r,c.anchor(n),cue)[target];dyn=q.prior;v=q.probability
        rows.append((y-(common if v is None else v))**2)
        deploy.append((y-(dyn if v is None else v))**2)
        prior.append((y-common)**2);coverage+=v is not None
    return {"brier":float(np.mean(rows)),"deployment_brier":float(np.mean(deploy)),
            "prior_brier":float(np.mean(prior)),"coverage":coverage/len(rows),"n":len(rows)}


def run_seed(seed,worlds):
    m,u,f,b=learn(seed)
    train,n1=dataset(seed,8100,32,"rfc08-seed-fit",m,u,f,b)
    val,n2=dataset(seed,8200,16,"rfc08-seed-select",m,u,f,b)
    cal,n3=dataset(seed,8300,16,"rfc08-seed-cal",m,u,f,b)
    frozen=AffordanceBank.fit(b,train,val,cal)
    learners={k:EpistemicLearner(b,frozen) for k in MODES}
    old=ContinualAffordance(b,frozen);records=[]
    for pi,phase in enumerate(PHASES):
        for j in range(worlds):
            c,h,cue,rng=shifted_world(seed,41000+pi*worlds+j,m,u,f,b,phase)
            a,z,opt=tasks(h,c.ids,None,rng,1)[0];noise=int(rng.integers(0,2**30));tag=c.world+":task"
            results={}
            for mode,L in learners.items():
                quota=0 if mode=="passive" else L.acquisition_quota(EXTRA) if mode=="adaptive" else EXTRA
                ledger=EvidenceLedger(c);ticket=L.begin(c,ledger,cue)
                forecast=full_score(c,h,cue,None,b,frozen,ticket=ticket)
                rec=feedback_run(c,h,cue,ledger,ticket,a,z,noise,tag+":"+mode,mode,quota)
                update=L.finish(ledger)
                assert update.rows==rec["distinct"]
                results[mode]={**rec,**forecast,"expert":ticket.snapshot.expert_id,"next":update.expert_after,
                               "reason_update":update.reason,"regime":update.regime,"fit_rows":update.fit_rows,
                               "candidate":update.candidate,"experts":len(L.experts)}
            l=EvidenceLedger(c);snap=old.begin(c,l,cue)
            forecast=full_score(c,h,cue,snap,b,frozen)
            rec,_,_=episode(c,h,a,z,np.random.default_rng(noise),tag+":rfc07",planner=AffordancePlanner(c,snap,cue),
                            ledger=l,max_attempts=TOTAL,budget=BUDGET)
            first={}
            for e in l.receipts:
                if l.edge(e.source,e.relation).status!="conflict":first.setdefault((e.source,e.relation),e)
            if first:old.finish(l,[(e,()) for e in first.values()])
            else:old.cancel()
            results["rfc07"]={**forecast,"success":rec["success"],"attempts":rec["attempts"],
                              "energy":float(rec["attempts"]),"mission_attempts":rec["attempts"],"distinct":len(first),
                              "mission_blocked":rec["blocked"],"expert":snap.expert}
            forecast=full_score(c,h,cue,frozen,b,frozen)
            rec,_,_=episode(c,h,a,z,np.random.default_rng(noise),tag+":frozen",planner=AffordancePlanner(c,frozen,cue),
                            max_attempts=TOTAL,budget=BUDGET)
            results["frozen"]={**forecast,"success":rec["success"],"attempts":rec["attempts"],
                               "energy":float(rec["attempts"]),"mission_attempts":rec["attempts"],"mission_blocked":rec["blocked"]}
            records.append({"phase":phase,"j":j,"start":a,"goal":z,"oracle_steps":opt,**results})
    return {"seed":seed,"seed_id":frozen.snapshot,"seed_observations":n1+n2+n3,"records":records,
            "work":{k:{"fit_calls":L.fit_calls,"fit_rows":L.fit_rows,"feature_calls":L.feature_calls,
                       "expert_scores":L.expert_scores,"operator_macs":L.operator_macs,"events":len(L.seen)}
                    for k,L in learners.items()}}


def summarize(trials):
    phases={}
    for phase in PHASES:
        rr=[r for t in trials for r in t["records"] if r["phase"]==phase]
        late=[r for r in rr if r["j"]>=max(x["j"] for x in rr)-7]
        phases[phase]={"worlds":len(rr),"policies":{}}
        for mode in (*MODES,"rfc07","frozen"):
            r=[x[mode] for x in rr];l=[x[mode] for x in late]
            agg={"success":sum(x["success"] for x in r),"attempts":sum(x["attempts"] for x in r),
                 "energy":sum(x["energy"] for x in r),"mission_attempts":sum(x["mission_attempts"] for x in r),
                 "mission_blocked":sum(x["mission_blocked"] for x in r),
                 "brier":float(np.mean([x["brier"] for x in r])),
                 "late_brier":float(np.mean([x["brier"] for x in l])),
                 "late_deployment_brier":float(np.mean([x["deployment_brier"] for x in l])),
                 "late_coverage":float(np.mean([x["coverage"] for x in l])),
                 "prior_brier":float(np.mean([x["prior_brier"] for x in r]))}
            if mode!="frozen":agg["active_worlds"]=sum(x.get("expert") is not None for x in r)
            if mode in MODES:
                for k in ("distinct","task_distinct","extra_distinct","extra_attempts","extra_blocked","cells","experience_expansions","experience_generated","frontier_scores","coverage_checks","total_expansions","quota","post_goal_unreachable"):
                    agg[k]=sum(x[k] for x in r)
                agg["new_candidates"]=sum(x["candidate"] is not None for x in r)
                agg["drift_alarms"]=sum(x["reason_update"]=="drift_suspend" for x in r)
                agg["seed_used"]=sum(x[mode]["expert"]==t["seed_id"] for t in trials for x in t["records"] if x["phase"]==phase)
            phases[phase]["policies"][mode]=agg
    return {"phases":phases,"work":{k:{m:sum(t["work"][k][m] for t in trials) for m in trials[0]["work"][k]} for k in MODES},
            "seed_observations":sum(t["seed_observations"] for t in trials)}


def run(worlds,seeds):
    trials=[]
    for seed in seeds:
        trials.append(run_seed(seed,worlds))
        print(f"RFC-08 seed {seed}: {4*worlds} paired worlds complete",file=sys.stderr,flush=True)
    return {"scope":"synthetic physically contiguous navigation, post-goal exploration, no oracle training labels; full-graph evaluator only; fixed cue and supplied opaque world boundary; no native claims",
            "numpy":np.__version__,"total_budget":TOTAL,"extra_budget":EXTRA,"summary":summarize(trials),"trials":trials}


def validate_release(data):
    """Broad reproducibility gates established from the five-seed release.

    Do not assert superiority over uniform/novelty on every seed or hide
    nonzero null activation / post-goal stranding. All modes remain research.
    """
    assert len(data["trials"])==5 and all(len(t["records"])==192 for t in data["trials"])
    assert [t["seed"] for t in data["trials"]]==list(SEEDS)
    p=data["summary"]["phases"]
    for phase in ("original","original_return"):
        a=p[phase]["policies"]
        assert a["passive"]["late_brier"]<a["rfc07"]["late_brier"]
    a=p["reversed"]["policies"]
    assert a["adaptive"]["late_brier"]<a["rfc07"]["late_brier"]
    assert a["adaptive"]["late_brier"]<a["frozen"]["late_brier"]
    assert sum(v["policies"]["adaptive"]["energy"] for v in p.values())<sum(v["policies"]["epistemic"]["energy"] for v in p.values())


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out");p.add_argument("--worlds",type=int,default=48);p.add_argument("--seeds",type=int,default=5)
    a=p.parse_args()
    if not 8<=a.worlds<=96 or not 1<=a.seeds<=len(SEEDS):raise ValueError("invalid bounded audit")
    data=run(a.worlds,SEEDS[:a.seeds])
    if a.worlds==48 and a.seeds==len(SEEDS):validate_release(data)
    s=json.dumps(data,indent=2,sort_keys=True)
    if a.out:
        with open(a.out,"w") as f:f.write(s+"\n")
    else:print(s)
