"""Bounded program discovery via delayed scalar observations of learned chart.

All algorithms share the same learned operator bank and source panel. Hidden
path IDs/desired vectors are visible only to the feedback/evaluation harness.
"""
from __future__ import annotations
import argparse
from collections import Counter,deque
from itertools import product
import json
from pathlib import Path
import numpy as np
from .adaptive_path import PathPolicy,PathExecutor,Chemistry,ScalarFeedback
from .latent_chart import acquire_latent_chart
from .benchmark_latent_chart import world,rows_for,sequential
from .learn_phase import relative_error


SEEDS=(13301,13309,13313,13327,13331,13337,13339,13367)
A_CTX=((0,0,0),(0,1,1),(1,0,1))
B_CTX=((1,1,0),(0,1,0),(1,0,0))
HELD_CTX=((0,0,1),(1,1,1))
CHEM=(Chemistry(.30,.20),Chemistry(.70,.20),Chemistry(1.,.04))
NAMES=("0","1","2","3")
PHASE_BUDGET=320
DELAY=3
SUCCESS_THRESHOLD=.15
POLICIES=("incremental","flat","round_robin","random","sham","full_calibration_fixed",
          "incremental_factor","flat_factor","sham_factor","full_calibration_factor",
          "incremental_program","flat_program","full_calibration_program","full_calibration_factor_confirmed",
          "incremental_factor_guard","flat_factor_guard","incremental_program_guard")


class ObservedWorld:
    def __init__(self,seed,law):
        self.seed=seed;self.law=law
        rng=np.random.default_rng(seed+650)
        self.truth,q,groups=world(rng,"shared_pair",4)
        src=rng.normal(size=(64+48,32))+1j*rng.normal(size=(64+48,32))
        f,c=rows_for(rng,self.truth,src[:64],src[64:],.05)
        acq=acquire_latent_chart(f,c,seed=seed)
        if acq.model is None:raise RuntimeError("learned operator bank refused: "+acq.status)
        self.chart=acq.model
        self.acq={k:v for k,v in vars(acq).items()if k!="model"}
        allctx=tuple(A_CTX+B_CTX+HELD_CTX)
        if law in ("factorized","factorized_full_depth"):
            maps=[tuple(str(i)for i in rng.permutation(4)[:2])for j in range(3)]
            self.paths={c:tuple(maps[j][c[j]]for j in range(3))for c in allctx}
        elif law=="unstructured":
            self.paths={c:tuple(str(i)for i in rng.integers(0,4,3))for c in allctx}
        else:raise ValueError(law)

    def goal(self,context,chem):
        # The visible chemistry cap constrains the valid task's executable
        # prefix. Some high-cap contexts require only two operations; this
        # goal depth is not an explicit field passed to the selector.
        depth=min(3 if self.law=="factorized_full_depth"else 2+context[2],chem.depth())
        return self.paths[tuple(context)][:depth]

    def error(self,exe,x,path,target):
        actual=exe.run(x,path)
        desired=sequential(self.truth,x,target)
        return relative_error(desired,actual)

    def feedback(self,exe,x,ticket,chem,mode):
        target=self.goal(ticket.context,chem)
        err=self.error(exe,x,ticket.path,target)
        terminal=float(err<=SUCCESS_THRESHOLD)
        observed=[]
        if mode=="intermediate":
            for j in range(1,len(ticket.path)):
                # Separate observed scalar comparisons to the actual hidden
                # intermediate state; this is extra information, not inferred
                # from terminal success. Count each one as a feedback unit.
                if j>len(target):
                    # An extra physically proposed prefix has no corresponding
                    # task stage, yet is still executed and charged.
                    exe.run(x,ticket.path[:j]);v=0.
                else:v=float(self.error(exe,x,ticket.path[:j],target[:j])<=SUCCESS_THRESHOLD)
                observed.append(v)
        return ScalarFeedback(ticket.id,terminal,tuple(observed)),err


def phase_schedule(seed,stage,contexts,n=PHASE_BUDGET+1):
    r=np.random.default_rng(seed+7001+stage*1000)
    pairs=list(product(contexts,range(len(CHEM))))
    sampled=[]
    while len(sampled)<n:
        for i in r.permutation(len(pairs)):
            c,j=pairs[int(i)]
            z=r.normal(size=32)+1j*r.normal(size=32);z=z/np.linalg.norm(z)
            sampled.append((c,CHEM[j],z))
    return sampled[:n]


def run_phase(policy,env,executor,stage,contexts,budget,mode,forced=False):
    schedule=phase_schedule(env.seed,stage,contexts,max(budget,1)+1)if not forced else None
    forced_rows=[]
    if forced:
        rng=np.random.default_rng(env.seed+9000+stage)
        for c in contexts:
            for chem in CHEM:
                for depth in range(1,chem.depth()+1):
                    for path in product(NAMES,repeat=depth):
                        z=rng.normal(size=32)+1j*rng.normal(size=32);z/=np.linalg.norm(z)
                        forced_rows.append((c,chem,z,path))
        budget=sum(1 if mode=="terminal"else len(p)for c,ch,z,p in forced_rows)
    remaining=budget;pending=deque();ledger=[];idx=0
    before=policy.feedback_count
    while remaining>0:
        if forced:
            c,chem,z,path=forced_rows[idx]
            t=policy.force_observation_ticket(c,chem,path,remaining)
        else:
            c,chem,z=schedule[idx]
            t=policy.choose(c,chem,remaining)
        feedback,err=env.feedback(executor,z,t,chem,mode)
        remaining-=t.feedback_units
        assert remaining>=0
        # Data row recorded outside the policy. Relative error is not provided
        # to observe(), only opaque scalar feedback after the delay.
        ledger.append({"ticket":t.id,"source_index":idx,"context":list(c),"atp":chem.atp,"ado":chem.ado,
           "depth_cap":t.depth_cap,"path":list(t.path),"terminal":feedback.terminal,
           "intermediate":list(feedback.intermediate),"scalar_units":t.feedback_units,"exact_path_diagnostic":int(t.path==env.goal(c,chem)),
           "relative_error_diagnostic":err})
        pending.append(feedback)
        if len(pending)>DELAY:policy.observe(pending.popleft())
        idx+=1
    while pending:policy.observe(pending.popleft())
    assert policy.feedback_count-before==budget and not policy.pending
    return {"feedback_units":budget,"episodes":len(ledger),"terminal_success":int(sum(r["terminal"]for r in ledger)),
      "intermediate_observed":sum(len(r["intermediate"])for r in ledger),"ledger":ledger,
      "path_count_after":len(policy.paths),"metrics_after":policy.metrics()}


def confirm_phase(policy,env,executor,stage,contexts,mode,repeats=3):
    """Expensive fixed CAL confirmation using currently selected successful
    paths, not oracle. Replay budget is charged, no HELD outcome used."""
    rng=np.random.default_rng(env.seed+51100+stage)
    ledger=[]
    for c in contexts:
        for chem in CHEM:
            path=policy.select_greedy(c,chem)
            for _ in range(repeats):
                z=rng.normal(size=32)+1j*rng.normal(size=32);z/=np.linalg.norm(z)
                t=policy.force_observation_ticket(c,chem,path,3)
                f,err=env.feedback(executor,z,t,chem,mode)
                policy.observe(f)
                ledger.append({"ticket":t.id,"context":list(c),"atp":chem.atp,"ado":chem.ado,"path":list(path),
                    "terminal":f.terminal,"intermediate":list(f.intermediate),"scalar_units":t.feedback_units})
    return {"feedback_units":sum(r["scalar_units"]for r in ledger),"episodes":len(ledger),"ledger":ledger}



def evaluate(policy,env,contexts,seed):
    # Independent held source vectors, no selector update nor outcomes fed back.
    rng=np.random.default_rng(seed);executor=PathExecutor(env.chart,16);rows=[]
    before=policy.metrics().copy()
    for c in contexts:
        for chem in CHEM:
            for rep in range(4):
                z=rng.normal(size=32)+1j*rng.normal(size=32);z/=np.linalg.norm(z)
                if policy.strategy=="random":
                    options=[p for p in sorted(policy.paths)if len(p)<=chem.depth()]
                    path=options[int(rng.integers(len(options)))]
                else:path=policy.select_greedy(c,chem)
                goal=env.goal(c,chem)
                error=env.error(executor,z,path,goal)
                rows.append({"context":list(c),"cap":chem.depth(),"rep":rep,"path":list(path),
                  "goal_length":len(goal),"success":int(error<=SUCCESS_THRESHOLD),"error":error,
                  "exact_path":int(path==goal),"reversed_wrong":int(len(goal)>1 and tuple(reversed(goal))!=goal and path==tuple(reversed(goal)))})
    assert policy.metrics()==before
    return {"success":sum(r["success"]for r in rows),"exact_path":sum(r["exact_path"]for r in rows),"n":len(rows),
      "wrong_reverse":sum(r["reversed_wrong"]for r in rows),"mean_error":float(np.mean([r["error"]for r in rows])),
      "by_depth":{str(k):{"success":sum(r["success"]for r in rows if r["goal_length"]==k),
        "n":sum(r["goal_length"]==k for r in rows)}for k in (1,2,3)},"rows":rows}


def run_policy(env,mode,name,seed,budget):
    strategy={"incremental":"incremental","flat":"flat","round_robin":"round_robin",
              "random":"random","sham":"incremental","full_calibration_fixed":"round_robin",
              "incremental_factor":"incremental","flat_factor":"flat","sham_factor":"incremental",
              "full_calibration_factor":"round_robin","incremental_program":"incremental","flat_program":"flat",
              "full_calibration_program":"round_robin","full_calibration_factor_confirmed":"round_robin",
              "incremental_factor_guard":"incremental","flat_factor_guard":"flat","incremental_program_guard":"incremental"}[name]
    p=PathPolicy(NAMES,max_depth=3,mode=mode,strategy=strategy,seed=seed,max_candidates=84,
                 max_new=2,exploration=.35,prefix_weight=.55,sham=name in ("sham","sham_factor"),
                 factor_model=name.endswith("_factor")or "_factor_"in name,
                 program_model=name.endswith("_program")or "_program_"in name,retention_guard=name.endswith("_guard"))
    exe=PathExecutor(env.chart,16)
    forced=name.startswith("full_calibration")
    a=run_phase(p,env,exe,0,A_CTX,budget,mode,forced)
    if name=="full_calibration_factor_confirmed":a["extra_confirmation"]=confirm_phase(p,env,exe,0,A_CTX,mode)
    old=evaluate(p,env,A_CTX,env.seed+101001)
    b=run_phase(p,env,exe,1,B_CTX,budget,mode,forced)
    if name=="full_calibration_factor_confirmed":b["extra_confirmation"]=confirm_phase(p,env,exe,1,B_CTX,mode)
    old_after=evaluate(p,env,A_CTX,env.seed+101001)
    new=evaluate(p,env,B_CTX,env.seed+101009)
    held=evaluate(p,env,HELD_CTX,env.seed+101011)
    assert len(old["rows"])==len(old_after["rows"])
    retained=sum(x["success"]and y["success"]for x,y in zip(old["rows"],old_after["rows"]))
    attempts=a["ledger"]+b["ledger"]+a.get("extra_confirmation",{}).get("ledger",[])+b.get("extra_confirmation",{}).get("ledger",[])
    attempted={tuple(r["path"])for r in attempts}|{tuple(r["path"][:j])for r in attempts for j in range(1,len(r["intermediate"])+1)}
    rewarded={tuple(r["path"])for r in attempts if r["terminal"]>.5}
    held["success_path_never_executed"]=sum(r["success"]for r in held["rows"]if tuple(r["path"])not in attempted)
    held["success_path_never_rewarded"]=sum(r["success"]for r in held["rows"]if tuple(r["path"])not in rewarded)
    return {"A":a,"B":b,"old_before":old,"old_after":old_after,"new":new,"held":held,
            "old_success_retained":retained,"old_success_before":old["success"],
            "metrics":p.metrics(),"executor":exe.metrics(),"admissions":p.admissions}


def run(seed,budget,policies=POLICIES,laws=("factorized","unstructured"),modes=("terminal","intermediate")):
    rows=[]
    for law in laws:
        env=ObservedWorld(seed,law)
        for mode in modes:
            cond={"law":law,"mode":mode,"bank_acquisition":env.acq,"bank_parameter_bytes":env.chart.parameter_nbytes,
                  "hidden_goals_for_reproduction_only":{str(k):v for k,v in env.paths.items()},
                  "policies":{}}
            for name in policies:
                i=POLICIES.index(name)
                cond["policies"][name]=run_policy(env,mode,name,seed+20+i,budget)
            rows.append(cond)
    return {"seed":seed,"conditions":rows}


def aggregate(data):
    import functools
    from collections import defaultdict
    grouped=defaultdict(list)
    for row in data["seeds"]:
        for condition in row["conditions"]:
            grouped[(condition["law"],condition["mode"])].append(condition)
    out={"seeds":[r["seed"]for r in data["seeds"]],"feedback_per_phase":data["feedback_per_phase"],"groups":[]}
    for (law,mode),conds in grouped.items():
        group={"law":law,"mode":mode,"n_seeds":len(conds),"policies":{}}
        names=list(conds[0]["policies"])
        for name in names:
            rows=[c["policies"][name]for c in conds]
            def sumv(path):return sum(functools.reduce(lambda a,k:a[k],path.split("."),r)for r in rows)
            r={k:sumv(k)for k in ("old_before.success","old_before.n","old_after.success","old_after.n","new.success","new.n",
              "held.success","held.n","held.exact_path","held.success_path_never_executed","held.success_path_never_rewarded",
              "old_success_retained","old_success_before","metrics.feedback_scalars","metrics.terminal_scalars","metrics.intermediate_scalars",
              "metrics.synthesized_paths","executor.cache_hit","executor.cache_miss","executor.complex_products",
              "A.terminal_success","B.terminal_success")}
            r["held_depth"]={str(j):{"success":sumv(f"held.by_depth.{j}.success"),"n":sumv(f"held.by_depth.{j}.n")}for j in (1,2,3)}
            for fld in ("metrics.admitted_paths","metrics.evidence_records","metrics.choose_ms","metrics.observe_ms",
                        "executor.peak_compiled_bytes","executor.bank_bytes","executor.actual_path_exec_ms","executor.actual_compile_ms"):
                r["mean_"+fld]=sumv(fld)/len(rows)
            r["extra_confirmation_scalars"]=sum(r0.get(stage,{}).get("extra_confirmation",{}).get("feedback_units",0)for r0 in rows for stage in ("A","B"))
            group["policies"][name]=r
        out["groups"].append(group)
    return out


def pack_evidence(source,manifest):
    """Per-seed lossless compressed JSON pieces, each connector-friendly."""
    import lzma,hashlib
    data=json.loads(source.read_text())
    paths=[]
    stem=source.stem
    for row in data["seeds"]:
        fragment={**data,"seeds":[row]}
        raw=json.dumps(fragment,allow_nan=False,separators=(",",":")).encode()
        z=lzma.compress(raw,preset=6)
        if len(z)>=700*1024:raise ValueError("per-seed receipt exceeds connector shard cap")
        path=manifest.parent/f"{stem}_{row['seed']}.json.xz"
        path.write_bytes(z)
        assert json.loads(lzma.decompress(path.read_bytes()))==fragment
        paths.append({"path":path.name,"seed":row["seed"],"nbytes":len(z),"sha256":hashlib.sha256(z).hexdigest()})
    rebuilt={**data,"seeds":[]}
    for row in paths:
        z=(manifest.parent/row["path"]).read_bytes()
        assert hashlib.sha256(z).hexdigest()==row["sha256"]
        d=json.loads(lzma.decompress(z))
        rebuilt["seeds"].extend(d["seeds"])
    assert rebuilt==data
    canonical=hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()
    manifest.write_text(json.dumps({"format":"BLUE-adaptive-path-seed-receipts-v1","canonical_sha256":canonical,
        "parts":paths,"verified_reconstruction":True},indent=2)+"\n")
    summary_path=manifest.parent/(stem+"_summary.json")
    summary_path.write_text(json.dumps(aggregate(data),indent=2,allow_nan=False)+"\n")
    print("verified seed receipts",manifest,len(paths),"total bytes",sum(p["nbytes"]for p in paths),flush=True)


def rebuild_evidence(manifest,target):
    import lzma,hashlib
    m=json.loads(manifest.read_text())
    rows=[];meta=None
    for p in m["parts"]:
        if Path(p["path"]).name!=p["path"]:raise ValueError("local fragment filenames only")
        b=(manifest.parent/p["path"]).read_bytes()
        assert len(b)==p["nbytes"]and hashlib.sha256(b).hexdigest()==p["sha256"]
        fragment=json.loads(lzma.decompress(b))
        if meta is None:meta={k:v for k,v in fragment.items()if k!="seeds"}
        else:assert meta=={k:v for k,v in fragment.items()if k!="seeds"}
        assert len(fragment["seeds"])==1 and fragment["seeds"][0]["seed"]==p["seed"]
        rows.extend(fragment["seeds"])
    result={**meta,"seeds":rows}
    assert hashlib.sha256(json.dumps(result,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()==m["canonical_sha256"]
    target.write_text(json.dumps(result,allow_nan=False,separators=(",",":"))+"\n")
    print("verified adaptive path reconstruction",target,flush=True)



def replay_retention_toggle(source,output):
    """Same-trained-policy counterfactual, no new feedback or training.

    Reconstruct exact-context recent terminal history from already observed
    ledgers and toggle the greedy retention rule. Re-execute actual learned
    chart on the same held A source panel, not just compare path IDs.
    """
    data=json.loads(source.read_text());out=[]
    for row in data["seeds"]:
        envs={}
        result={"seed":row["seed"],"conditions":[]}
        for c in row["conditions"]:
            law,mode=c["law"],c["mode"]
            if law not in envs:envs[law]=ObservedWorld(row["seed"],law)
            env=envs[law];d={"law":law,"mode":mode,"policies":{}}
            for name in ("incremental_factor","flat_factor","incremental_program","flat_program"):
                if name not in c["policies"]:continue
                p=c["policies"][name];z={}
                for stage in ("old_before","old_after"):
                    ledger=list(p["A"]["ledger"])
                    if stage=="old_after":ledger+=p["B"]["ledger"]
                    recent=__import__("collections").defaultdict(lambda:deque(maxlen=8))
                    for r in ledger:
                        recent[(tuple(r["context"]),int(r["depth_cap"]),tuple(r["path"]))].append(r["terminal"])
                    rng=np.random.default_rng(row["seed"]+101001);rows=[];exe=PathExecutor(env.chart,16)
                    for r in p[stage]["rows"]:
                        ctx=tuple(r["context"]);cap=int(r["cap"]);chem=CHEM[cap-1]
                        x=rng.normal(size=32)+1j*rng.normal(size=32);x/=np.linalg.norm(x)
                        candidates=[]
                        for (a,b,path),h in recent.items():
                            if a==ctx and b==cap and len(h)>=2 and all(v>.5 for v in tuple(h)[-min(3,len(h)):]):
                                candidates.append((sum(h)/len(h),len(h),-len(path),path))
                        chosen=max(candidates)[-1]if candidates else tuple(r["path"])
                        e=env.error(exe,x,chosen,env.goal(ctx,chem))
                        rows.append({"original_path":r["path"],"guard_path":list(chosen),"original_success":r["success"],
                           "guard_success":int(e<=SUCCESS_THRESHOLD),"guard_error":e,"verified":bool(candidates)})
                    z[stage]={"original_success":p[stage]["success"],"guard_success":sum(r["guard_success"]for r in rows),
                       "changed_paths":sum(r["original_path"]!=r["guard_path"]for r in rows),"rows":rows}
                z["guard_retained"]=sum(a["guard_success"]and b["guard_success"]for a,b in zip(z["old_before"]["rows"],z["old_after"]["rows"]))
                z["original_retained"]=p["old_success_retained"];d["policies"][name]=z
            result["conditions"].append(d)
        out.append(result)
    output.write_text(json.dumps({"method":"same observed histories; guard toggle only; actual learned chart re-evaluation; no feedback", "seeds":out},allow_nan=False,separators=(",",":"))+"\n")
    print("verified guard replay",output,flush=True)



def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    p.add_argument("--budget",type=int,default=PHASE_BUDGET)
    p.add_argument("--output",type=Path,default=Path(__file__).with_name("adaptive_path_evidence.json"))
    p.add_argument("--policies",nargs="+",choices=POLICIES,default=list(POLICIES))
    p.add_argument("--laws",nargs="+",choices=["factorized","factorized_full_depth","unstructured"],default=["factorized","unstructured"])
    p.add_argument("--modes",nargs="+",choices=["terminal","intermediate"],default=["terminal","intermediate"])
    p.add_argument("--pack-source",type=Path)
    p.add_argument("--rebuild-manifest",type=Path)
    p.add_argument("--guard-source",type=Path)
    args=p.parse_args()
    if args.guard_source:
        replay_retention_toggle(args.guard_source,args.output);return
    if args.pack_source:
        pack_evidence(args.pack_source,args.output);return
    if args.rebuild_manifest:
        rebuild_evidence(args.rebuild_manifest,args.output);return
    rows=[]
    for s in args.seeds:
        rows.append(run(s,args.budget,tuple(args.policies),tuple(args.laws),tuple(args.modes)))
        data={"method":"actual learned chart compositions, detached hidden path law; no native ticks",
              "max_depth":3,"max_candidates":84,"feedback_per_phase":args.budget,
              "delayed_decisions":DELAY,"success_threshold":SUCCESS_THRESHOLD,"seeds":rows,
              "expected_seeds":args.seeds,"status":"complete"if len(rows)==len(args.seeds)else"in_progress"}
        tmp=args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(data,allow_nan=False,separators=(",",":"))+"\n");tmp.replace(args.output)
        print(s,"complete",flush=True)
    print("saved",args.output,flush=True)
if __name__=="__main__":main()
