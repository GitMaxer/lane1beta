"""RFC13 paired on-policy RFC12 index equivalence and exact risk certificates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile
import time
import numpy as np
from event_audit import (PHASES,feedback_run,learn,dataset,shifted_world,tasks,
                         AffordanceBank,PersistentContextLearner,OutcomeMemory,EvidenceLedger)
from geometric_credit import FiberMemory,GeometryCreditPlanner
from structural_compression import IncrementalFiberMemory,RiskCertifiedPlanner
from credit_checkpoint import credit_bytes,save_credit,restore_credit
from credit_audit import COUNTERS

SEEDS=(1163,1181,1201)
PILOT=(1153,)
MODES=("deferred","indexed","energy_route","certified_route","certified_restart")
FIELDS=("success","energy","attempts","expansions","generated","potential_scans","integration_macs",
        "route_hits","route_feedback","route_nominal","route_rejections","route_candidates","route_scans",
        "certified_bounds","bound_rejections","bound_construct","bound_relax","fiber_index_rows","events","switches")


def behavior(rec):
    return {k:v for k,v in rec.items() if not (k.startswith("incremental_") or k=="fiber_index_rows")}


def run_seed(seed,worlds,checkpoint_dir=None):
    m,u,f,b=learn(seed)
    train,n1=dataset(seed,13100,32,"rfc13-seed-fit",m,u,f,b)
    val,n2=dataset(seed,13200,16,"rfc13-seed-select",m,u,f,b)
    cal,n3=dataset(seed,13300,16,"rfc13-seed-cal",m,u,f,b)
    frozen=AffordanceBank.fit(b,train,val,cal)
    Ls={mode:PersistentContextLearner(b,frozen) for mode in MODES}
    Ms={mode:OutcomeMemory() for mode in MODES}
    Fs={mode:(FiberMemory if mode in ("deferred","energy_route") else IncrementalFiberMemory)(b.snapshot) for mode in MODES}
    records=[];checks=[];view_checks=0
    begin_ns={mode:0 for mode in MODES}
    rebuild_count=0;rebuild_ns=0
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"credit.json"
        for pi,phase in enumerate(PHASES):
            for j in range(worlds):
                actual=phase.removesuffix("_return")
                c,h,cue,rng=shifted_world(seed,111000+pi*worlds+j,m,u,f,b,actual)
                a,z,opt=tasks(h,c.ids,None,rng,1)[0];noise=int(rng.integers(0,2**30));results={};views={}
                for mode in MODES:
                    L,M,F=Ls[mode],Ms[mode],Fs[mode];ledger=EvidenceLedger(c)
                    ticket=L.begin(c,ledger,cue);snap=M.begin(ticket,ledger)
                    t0=time.perf_counter_ns();fib=F.begin(ticket,ledger);begin_ns[mode]+=time.perf_counter_ns()-t0
                    views[mode]=fib
                    tag=c.world+":task:"+("deferred" if mode=="indexed" else "certified_route" if mode=="certified_restart" else mode)
                    def factory(c,t,s):
                        cls=RiskCertifiedPlanner if mode in ("certified_route","certified_restart") else GeometryCreditPlanner
                        return cls(c,t,s,fib,route=mode in ("energy_route","certified_route","certified_restart"))
                    def finish(session,planner):
                        bounds=planner.risk_bound if isinstance(planner,RiskCertifiedPlanner) else None
                        return {**F.finish(session,planner),**{k:getattr(planner,k) for k in COUNTERS},
                                "certified_bounds":getattr(planner,"certified_bounds",0),
                                "bound_rejections":getattr(planner,"bound_rejections",0),
                                "bound_construct":bounds.construct if bounds else 0,
                                "bound_relax":bounds.relax if bounds else 0,
                                "bound_hits":bounds.hits if bounds else 0}
                    rec=feedback_run(c,h,cue,ledger,ticket,a,z,noise,tag,mode,0,M,snap,
                                     planner_factory=factory,finish_hook=finish)
                    update=L.finish(ledger);assert update.rows==rec["distinct"]
                    results[mode]=rec
                # Immutable snapshot before update must still equal the
                # independently rebuilt counterpart after both have changed.
                for ref,rep in (("deferred","indexed"),("certified_route","certified_restart")):
                    assert dict(views[ref].index)==dict(views[rep].index)
                    assert dict(views[ref].routes)==dict(views[rep].routes)
                    assert behavior(results[ref])==behavior(results[rep])
                    view_checks+=1
                if (j+1)%16==0 or j+1==worlds:
                    ref,rd=credit_bytes(Ls["deferred"],Ms["deferred"],Fs["deferred"])
                    assert credit_bytes(Ls["indexed"],Ms["indexed"],Fs["indexed"])==(ref,rd)
                    L,M,F=Ls["certified_restart"],Ms["certified_restart"],Fs["certified_restart"]
                    digest,size=save_credit(path,L,M,F)
                    ref,rd=credit_bytes(Ls["certified_route"],Ms["certified_route"],Fs["certified_route"])
                    assert ref==path.read_bytes() and rd==digest
                    L,M,base,restored=restore_credit(ref,PersistentContextLearner(b,frozen),OutcomeMemory(),
                                                    expected_digest=digest,min_revision=L.revision)
                    F=IncrementalFiberMemory.from_memory(base);rebuild_count+=1;rebuild_ns+=F.update_ns
                    assert restored==digest and credit_bytes(L,M,F)==(ref,digest)
                    Ls["certified_restart"],Ms["certified_restart"],Fs["certified_restart"]=L,M,F
                    checks.append(dict(revision=L.revision,bytes=size,sha256=digest,worlds=len(F.worlds)))
                records.append(dict(phase=phase,j=j,oracle_steps=opt,**results))
            print(f"RFC13 navigation seed {seed}: {phase}, {worlds} worlds, {len(checks)} exact restores",flush=True)
    if checkpoint_dir:
        out=Path(checkpoint_dir)/f"rfc13-index-seed-{seed}.json"
        assert save_credit(out,Ls["certified_restart"],Ms["certified_restart"],Fs["certified_restart"])==(checks[-1]["sha256"],checks[-1]["bytes"])
    return dict(seed=seed,records=records,checkpoints=checks,view_checks=view_checks,begin_ns=begin_ns,
                indexed_update_ns=Fs["indexed"].update_ns,indexed_operations=Fs["indexed"].operations,
                indexed_rows=Fs["indexed"].row_updates,indexed_copies=Fs["indexed"].entry_copies,
                indexed_rank_checks=Fs["indexed"].route_rank_checks,rebuild_count=rebuild_count,rebuild_ns=rebuild_ns)


def _job(args):return run_seed(*args)


def summarize(trials):
    records=[r for t in trials for r in t["records"]]
    modes={mode:{k:sum(r[mode].get(k,0) for r in records) for k in FIELDS} for mode in MODES}
    ref=modes["deferred"];ix=modes["indexed"]
    assert all(ref[k]==ix[k] for k in FIELDS if k!="fiber_index_rows")
    assert modes["certified_route"]==modes["certified_restart"]
    return dict(paired_worlds=len(records),policies=modes,exact_views=sum(t["view_checks"] for t in trials),
                exact_restores=sum(len(t["checkpoints"]) for t in trials),
                raw_history_rows=ref["fiber_index_rows"],incremental_world_rows=sum(t["indexed_rows"] for t in trials),
                incremental_entry_copies=sum(t["indexed_copies"] for t in trials),
                incremental_rank_checks=sum(t["indexed_rank_checks"] for t in trials),
                incremental_entry_operations=sum(t["indexed_operations"] for t in trials),
                reference_begin_ns=sum(t["begin_ns"]["deferred"] for t in trials),
                index_begin_ns=sum(t["begin_ns"]["indexed"] for t in trials),
                index_update_ns=sum(t["indexed_update_ns"] for t in trials),
                max_checkpoint_bytes=max(c["bytes"] for t in trials for c in t["checkpoints"]),
                replica_rebuild_ns=sum(t["rebuild_ns"] for t in trials))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--jobs",type=int,default=3)
    p.add_argument("--worlds",type=int,default=40);p.add_argument("--pilot",action="store_true");p.add_argument("--checkpoint-dir");a=p.parse_args()
    if not 8<=a.worlds<=96 or not 1<=a.jobs<=8:raise ValueError("invalid bounded audit")
    if a.checkpoint_dir:Path(a.checkpoint_dir).mkdir(parents=True,exist_ok=True)
    seeds=PILOT if a.pilot else SEEDS
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        trials=list(pool.map(_job,[(s,a.worlds,a.checkpoint_dir) for s in seeds]))
    summary=summarize(trials)
    assert summary["exact_views"]==2*summary["paired_worlds"]
    if not a.pilot and a.worlds==40:
        assert summary["exact_restores"]==45
        assert summary["policies"]["energy_route"]["route_hits"]>0
        # The stronger certificate may conservatively abstain; exercise the
        # mechanism, not a demanded speedup or mission-quality outcome.
        assert summary["policies"]["certified_route"]["certified_bounds"]+summary["policies"]["certified_route"]["bound_rejections"]>0
    doc=dict(schema="rfc13-compression-v1",numpy=np.__version__,seeds=seeds,worlds=a.worlds,summary=summary,trials=trials)
    Path(a.out).write_text(json.dumps(doc,indent=2,allow_nan=False));print(json.dumps(summary,indent=2))
