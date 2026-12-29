"""RFC12 paired prequential audit, including independent ablations and restart."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
from event_audit import (PHASES, feedback_run, aggregate, learn, dataset, shifted_world,
                         tasks, full_score, AffordanceBank, PersistentContextLearner,
                         OutcomeMemory, EvidenceLedger)
from geometric_credit import FiberMemory, GeometryCreditPlanner
from credit_checkpoint import credit_bytes, save_credit, restore_credit

PILOT=(869,)
SEEDS=(877,911,947)
GUARDED_SEEDS=(971,1009,1031)
MODES=("deferred","credit","link","route","full","restart")
GUARDED_MODES=("deferred","route","full","guarded","guarded_restart")
COUNTERS=("route_lookups","route_candidates","route_edges","route_hits","route_integration_macs",
          "route_rejections","route_scans","route_context_checks","route_prefilter_checks","route_suppressed","credit_checks","credit_suppressed","credit_explored",
          "fiber_dimensions")
SUMS=COUNTERS+("fiber_rows","fiber_raw","fiber_corrected","fiber_supported","fiber_cells","fiber_index_rows",
              "credit_labels","credit_brier","credit_prior_brier","route_feedback","route_nominal","compute_action_rows","compute_action_nominal","guard_raw","guard_corrected","guard_shadow","guard_used")


def run_seed(seed,worlds,checkpoint_dir=None,guarded=False):
    modes=GUARDED_MODES if guarded else MODES
    reference,replica=("guarded","guarded_restart") if guarded else ("full","restart")
    m,u,f,b=learn(seed)
    train,n1=dataset(seed,12100,32,"rfc12-seed-fit",m,u,f,b)
    val,n2=dataset(seed,12200,16,"rfc12-seed-select",m,u,f,b)
    cal,n3=dataset(seed,12300,16,"rfc12-seed-cal",m,u,f,b)
    frozen=AffordanceBank.fit(b,train,val,cal)
    Ls={mode:PersistentContextLearner(b,frozen) for mode in modes}
    Ms={mode:OutcomeMemory() for mode in modes}
    Fs={mode:FiberMemory(b.snapshot) for mode in modes}
    records=[];checks=[]
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"credit.json"
        for pi,phase in enumerate(PHASES):
            for j in range(worlds):
                actual=phase.removesuffix("_return")
                c,h,cue,rng=shifted_world(seed,91000+pi*worlds+j,m,u,f,b,actual)
                a,z,opt=tasks(h,c.ids,None,rng,1)[0];noise=int(rng.integers(0,2**30));results={}
                for mode in modes:
                    L,M,F=Ls[mode],Ms[mode],Fs[mode];ledger=EvidenceLedger(c)
                    ticket=L.begin(c,ledger,cue);snap=M.begin(ticket,ledger);fib=F.begin(ticket,ledger)
                    tag=c.world+":task:"+(reference if mode==replica else mode)
                    def factory(c,t,s):
                        return GeometryCreditPlanner(c,t,s,fib,credit=mode in ("credit","full","restart"),
                                                     route=mode in ("route","full","restart"),link=mode in ("link","full","restart","guarded","guarded_restart"),
                                                     guard=mode in ("guarded","guarded_restart"))
                    def finish(session,planner):
                        return {**F.finish(session,planner),**{k:getattr(planner,k) for k in COUNTERS}}
                    forecast=full_score(c,h,cue,None,b,frozen,ticket=ticket)
                    rec=feedback_run(c,h,cue,ledger,ticket,a,z,noise,tag,mode,0,M,snap,
                                     planner_factory=factory,finish_hook=finish)
                    update=L.finish(ledger);assert update.rows==rec["distinct"]
                    results[mode]={**rec,**forecast,"expert":ticket.snapshot.expert_id,"next":update.expert_after,
                                   "reason_update":update.reason,"regime":update.regime,"fit_rows":update.fit_rows,
                                   "candidate":update.candidate,"experts":len(L.experts),"context_recalls":L.context_recalls,
                                   "context_births":L.context_births,"balanced_cells":L.last_balanced.cells if L.last_balanced else 0,
                                   "protected":len(L.protected)}
                assert results[reference]==results[replica],"restart diverged"
                if (j+1)%16==0 or j+1==worlds:
                    L,M,F=Ls[replica],Ms[replica],Fs[replica]
                    digest,size=save_credit(path,L,M,F)
                    ref,rd=credit_bytes(Ls[reference],Ms[reference],Fs[reference])
                    assert ref==path.read_bytes() and rd==digest
                    L,M,F,restored=restore_credit(ref,PersistentContextLearner(b,frozen),OutcomeMemory(),
                                                 expected_digest=digest,min_revision=L.revision)
                    assert restored==digest and credit_bytes(L,M,F)==(ref,digest)
                    Ls[replica],Ms[replica],Fs[replica]=L,M,F
                    checks.append(dict(revision=L.revision,bytes=size,sha256=digest,worlds=len(F.worlds),
                                       batches=len(F.batches),cells=sum(map(len,F.batches))))
                records.append({"phase":phase,"j":j,"start":a,"goal":z,"oracle_steps":opt,**results})
            print(f"RFC12 seed {seed}: {phase}, {worlds} worlds, {len(checks)} exact restores",file=sys.stderr,flush=True)
    if checkpoint_dir:
        out=Path(checkpoint_dir)/f"rfc12-seed-{seed}.json"
        assert save_credit(out,Ls[replica],Ms[replica],Fs[replica])==(checks[-1]["sha256"],checks[-1]["bytes"])
    return dict(seed=seed,records=records,checkpoints=checks,seed_observations=n1+n2+n3)


def summarize(trials,modes):
    def group(rr):
        output={}
        for mode in modes:
            r=[x[mode] for x in rr];a=aggregate(r,r)
            a.update({k:sum(x[k] for x in r) for k in SUMS})
            a["fiber_brier"]=a["fiber_corrected"]/max(1,a["fiber_rows"])
            a["fiber_prior_brier"]=a["fiber_raw"]/max(1,a["fiber_rows"])
            a["credit_brier_mean"]=a["credit_brier"]/max(1,a["credit_labels"])
            a["credit_prior_brier_mean"]=a["credit_prior_brier"]/max(1,a["credit_labels"])
            a["guard_brier"]=a["guard_corrected"]/max(1,a["fiber_rows"])
            a["guard_shadow_brier"]=a["guard_shadow"]/max(1,a["fiber_rows"])
            output[mode]=a
        return output
    rr=[r for t in trials for r in t["records"]]
    return dict(total=group(rr),phases={p:group([r for r in rr if r["phase"]==p]) for p in PHASES},
                checkpoint=dict(exact_restores=sum(len(t["checkpoints"]) for t in trials),
                                max_bytes=max(x["bytes"] for t in trials for x in t["checkpoints"]),
                                paired_worlds=len(rr)))


def _job(args):return run_seed(*args)


def run(seeds,worlds,jobs,checkpoint_dir=None,guarded=False):
    modes=GUARDED_MODES if guarded else MODES
    if not 8<=worlds<=96 or not 1<=jobs<=8:raise ValueError("invalid bounded audit configuration")
    if checkpoint_dir:Path(checkpoint_dir).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        trials=list(pool.map(_job,[(s,worlds,checkpoint_dir,guarded) for s in seeds]))
    return dict(schema="rfc12-v1",numpy=np.__version__,seeds=list(seeds),worlds_per_phase=worlds,
                modes=list(modes),summary=summarize(trials,modes),trials=trials)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--jobs",type=int,default=3)
    p.add_argument("--pilot",action="store_true");p.add_argument("--worlds",type=int,default=40)
    p.add_argument("--checkpoints-dir");p.add_argument("--guarded",action="store_true");args=p.parse_args()
    data=run(PILOT if args.pilot else (GUARDED_SEEDS if args.guarded else SEEDS),args.worlds,args.jobs,args.checkpoints_dir,args.guarded)
    s=data["summary"]["total"]
    assert s["guarded"]==s["guarded_restart"] if args.guarded else s["full"]==s["restart"]
    assert all(v["success"]==v["at_goal"] and v["extra_attempts"]==0 for v in s.values())
    assert s["deferred"]["route_hits"]==s["deferred"]["credit_explored"]==0
    if not args.pilot and args.worlds==40:
        assert s["route"]["route_hits"]>0 and s["route"]["route_hits"]==s["route"]["route_feedback"]
        assert s["full"]["credit_suppressed"]>0
        if args.guarded:assert s["guarded"]["guard_used"]>0
        assert data["summary"]["checkpoint"]["exact_restores"]==45
    Path(args.out).write_text(json.dumps(data,indent=2,allow_nan=False))
    print(json.dumps({m:{k:s[m][k] for k in ("success","integration_macs","expansions","events","switches",
          "route_hits","credit_suppressed","credit_explored","fiber_supported","fiber_brier","fiber_prior_brier")} for m in data["modes"]},indent=2))
