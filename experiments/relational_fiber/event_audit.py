"""RFC11 paired event-gate audit and deterministic checkpoint continuation."""
from collections import Counter
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import tempfile
from pathlib import Path
import numpy as np
from affordance_audit import dataset
from planning_audit import learn, tasks, measured, distances
from plasticity_audit import shifted_world
from predictive_affordance import AffordanceBank
from experience_acquisition import ExperienceSession, TicketRiskPlanner
from return_navigation import ReturnConstrainedSession
from mission_foraging import MissionForagingPlanner, PersistentContextLearner, OutcomeMemory
from event_epistemic import EventTriggeredPlanner, DeferredEventPlanner
from connectome_checkpoint import save_checkpoint, load_checkpoint, checkpoint_bytes
from recurrent_planning import EvidenceLedger, Feedback
from epistemic_audit import full_score, TOTAL, EXTRA, BUDGET
from mission_audit import aggregate as base_aggregate

PILOT=(641,)
SEEDS=(661,709,751)
DEFERRED_SEEDS=(773,811,853)
PHASES=("original","reversed","null","original_return","reversed_return")
MODES=("single","always","periodic","event","restart")
DEFERRED_MODES=("single","always","event","deferred","restart_deferred")

def feedback_run(c,h,cue,ledger,ticket,start,goal,noise,tag,mode,quota,memory,snapshot,*,planner_factory=None,finish_hook=None):
    rng=np.random.default_rng(noise)
    mission=mode!="single"
    if planner_factory is not None:planner=planner_factory(c,ticket,snapshot)
    elif mode in ("deferred","restart_deferred"):planner=DeferredEventPlanner(c,ticket,snapshot)
    elif mode in ("event","restart","periodic"):
        planner=EventTriggeredPlanner(c,ticket,snapshot,policy="periodic" if mode=="periodic" else "event")
    elif mode=="always":planner=MissionForagingPlanner(c,ticket,snapshot,calibrate=True)
    else:planner=TicketRiskPlanner(c,ticket)
    returning=False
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
    if isinstance(planner,EventTriggeredPlanner):
        result.update({k:getattr(planner,k) for k in ("gate_calls","events","gate_edges","gate_dimensions",
                       "gate_receipt_scans","event_switches","event_expansions","event_macs")})
        result["event_reasons"]=dict(planner.event_reasons)
        assert planner.events<=planner.max_events and planner.switches==planner.event_switches
    if finish_hook is not None:result.update(finish_hook(session,planner))
    result.update(memory.finish(session))
    result["return_cap"]=options.get("max_tour_risk",0.)
    return result


def run_seed(seed,worlds,variant="pre",checkpoint_dir=None,*,checkpoint_every=16):
    modes=MODES if variant=="pre" else DEFERRED_MODES
    reference,replica=("event","restart") if variant=="pre" else ("deferred","restart_deferred")
    m,u,f,b=learn(seed)
    train,n1=dataset(seed,10100,32,"rfc11-seed-fit",m,u,f,b)
    val,n2=dataset(seed,10200,16,"rfc11-seed-select",m,u,f,b)
    cal,n3=dataset(seed,10300,16,"rfc11-seed-cal",m,u,f,b)
    frozen=AffordanceBank.fit(b,train,val,cal)
    Ls={mode:PersistentContextLearner(b,frozen) for mode in modes}
    memories={mode:OutcomeMemory() for mode in modes};records=[];checkpoints=[]
    with tempfile.TemporaryDirectory(prefix="rfc11-") as directory:
        path=Path(directory)/"memory.json"
        for pi,phase in enumerate(PHASES):
            for j in range(worlds):
                actual="reversed" if phase=="reversed_return" else phase
                c,h,cue,rng=shifted_world(seed,71000+pi*worlds+j,m,u,f,b,actual)
                a,z,opt=tasks(h,c.ids,None,rng,1)[0];noise=int(rng.integers(0,2**30));results={}
                for mode,L in Ls.items():
                    ledger=EvidenceLedger(c);ticket=L.begin(c,ledger,cue)
                    memo=memories[mode];snap=memo.begin(ticket,ledger)
                    forecast=full_score(c,h,cue,None,b,frozen,ticket=ticket)
                    # Identical source event IDs deliberately in independent
                    # event/restart replicas; expected byte-exact continuation.
                    tag=c.world+":task:"+(reference if mode==replica else mode)
                    rec=feedback_run(c,h,cue,ledger,ticket,a,z,noise,tag,mode,0,memo,snap)
                    update=L.finish(ledger);assert update.rows==rec["distinct"]
                    results[mode]={**rec,**forecast,"expert":ticket.snapshot.expert_id,"next":update.expert_after,
                                   "reason_update":update.reason,"regime":update.regime,"fit_rows":update.fit_rows,
                                   "candidate":update.candidate,"experts":len(L.experts),"context_recalls":L.context_recalls,
                                   "context_births":L.context_births,"balanced_cells":L.last_balanced.cells if L.last_balanced else 0,
                                   "protected":len(L.protected)}
                assert results[reference]==results[replica],"restart diverged from uninterrupted replica"
                L=Ls[replica];M=memories[replica]
                if L.revision%checkpoint_every==0 or j+1==worlds:
                    digest,size=save_checkpoint(path,L,M)
                    reference_bytes,refdigest=checkpoint_bytes(Ls[reference],memories[reference])
                    assert refdigest==digest and path.read_bytes()==reference_bytes
                    fresh,new_m,restored=load_checkpoint(path,PersistentContextLearner(b,frozen),OutcomeMemory(),
                                                        expected_digest=digest,min_revision=L.revision)
                    assert restored==digest and fresh.protected==L.protected
                    Ls[replica]=fresh;memories[replica]=new_m
                    checkpoints.append({"revision":L.revision,"bytes":size,"sha256":digest,"experts":len(L.experts),
                                        "protected":len(L.protected),"seen":len(L.seen),"active":L.active})
                records.append({"phase":phase,"j":j,"start":a,"goal":z,"oracle_steps":opt,**results})
            print(f"RFC-11 seed {seed} {phase}: {worlds} paired worlds complete; {len(checkpoints)} exact restores",file=sys.stderr,flush=True)
    if checkpoint_dir is not None:
        out=Path(checkpoint_dir)/f"rfc11-{variant}-seed-{seed}.json"
        digest,size=save_checkpoint(out,Ls[replica],memories[replica])
        assert (digest,size)==(checkpoints[-1]["sha256"],checkpoints[-1]["bytes"])
    work={}
    for mode,L in Ls.items():
        w={k:getattr(L,k) for k in ("fit_calls","fit_rows","feature_calls","expert_scores","operator_macs",
                                 "context_births","context_recalls","context_switches","balance_dropped","fingerprint_ties",
                                 "evictions","verified_evictions","protected_saves")}
        work[mode]=w
    assert work[reference]==work[replica]
    return {"seed":seed,"seed_id":frozen.snapshot,"seed_observations":n1+n2+n3,"records":records,"work":work,"checkpoints":checkpoints}


def aggregate(r,l):
    a=base_aggregate(r,l)
    a.update({k:sum(x.get(k,0) for x in r) for k in ("gate_calls","events","gate_edges","gate_dimensions","gate_receipt_scans",
                                                   "event_switches","event_expansions","event_macs")})
    reasons=Counter()
    for x in r:reasons.update(x.get("event_reasons",{}))
    a["event_reasons"]=dict(reasons)
    return a


def summarize(trials,modes=MODES):
    phases={}
    for phase in PHASES:
        rr=[r for t in trials for r in t["records"] if r["phase"]==phase]
        last=max(x["j"] for x in rr)-7;late=[r for r in rr if r["j"]>=last]
        phases[phase]={"worlds":len(rr),"policies":{mode:aggregate([x[mode] for x in rr],[x[mode] for x in late]) for mode in modes}}
    rr=[r for t in trials for r in t["records"]];last=max(q["j"] for q in rr)-7
    total={mode:aggregate([x[mode] for x in rr],[x[mode] for x in rr if x["j"]>=last]) for mode in modes}
    checks=[q for t in trials for q in t["checkpoints"]]
    return {"phases":phases,"total":total,"work":{mode:{k:sum(t["work"][mode][k] for t in trials) for k in trials[0]["work"][mode]} for mode in modes},
            "checkpoint":{"exact_restores":len(checks),"max_bytes":max(x["bytes"] for x in checks),
                          "max_experts":max(x["experts"] for x in checks),"protected_restores":sum(x["protected"]>0 for x in checks),
                          "paired_continuation_worlds":len(rr)}}


def validate_release(data,variant="pre"):
    seeds=SEEDS if variant=="pre" else DEFERRED_SEEDS
    modes=MODES if variant=="pre" else DEFERRED_MODES
    reference,replica=("event","restart") if variant=="pre" else ("deferred","restart_deferred")
    assert [t["seed"] for t in data["trials"]]==list(seeds)
    assert all(len(t["records"])==len(PHASES)*40 for t in data["trials"])
    s=data["summary"]["total"]
    assert s[reference]==s[replica] and data["summary"]["checkpoint"]["protected_restores"]>0
    assert 0<s[reference]["events"]<=2*len(seeds)*len(PHASES)*40
    assert s[reference]["switches"]>0
    if variant=="pre":assert s["periodic"]["events"]>0
    assert s["single"]["switches"]==0 and s["always"]["switches"]>0
    assert all(s[m]["success"]==s[m]["at_goal"] and s[m]["extra_attempts"]==0 for m in modes)


def run(worlds,seeds,jobs=1,variant="pre",checkpoint_dir=None):
    if jobs==1:trials=[run_seed(seed,worlds,variant,checkpoint_dir) for seed in seeds]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            trials=list(pool.map(run_seed,seeds,[worlds]*len(seeds),[variant]*len(seeds),[checkpoint_dir]*len(seeds)))
    return {"scope":"synthetic traversal-only event arbitration, full quiescent memory restart; no native/GPU guarantee",
            "numpy":np.__version__,"total_budget":TOTAL,"summary":summarize(trials,MODES if variant=="pre" else DEFERRED_MODES),"trials":trials}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out");p.add_argument("--worlds",type=int,default=40)
    p.add_argument("--seeds",type=int,default=None);p.add_argument("--jobs",type=int,default=1);p.add_argument("--deferred",action="store_true");p.add_argument("--checkpoints-dir");p.add_argument("--pilot",action="store_true");a=p.parse_args()
    variant="deferred" if a.deferred else "pre"
    seeds=PILOT if a.pilot else (DEFERRED_SEEDS if a.deferred else SEEDS);n=a.seeds or len(seeds)
    if not 8<=a.worlds<=96 or not 1<=n<=len(seeds) or not 1<=a.jobs<=n:raise ValueError("invalid bounded audit")
    if a.checkpoints_dir:Path(a.checkpoints_dir).mkdir(parents=True,exist_ok=True)
    data=run(a.worlds,seeds[:n],a.jobs,variant,a.checkpoints_dir)
    if not a.pilot and a.worlds==40 and n==len(SEEDS):validate_release(data,variant)
    s=json.dumps(data,indent=2,sort_keys=True)
    if a.out:
        with open(a.out,"w") as f:f.write(s+"\n")
    else:print(s)
