#!/usr/bin/env python3
"""V54 fresh native owners: soft-address risk/coverage calibration."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
from dataclasses import dataclass,asdict
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_soft_dht_scan import run,ARMS

def groups(rows):
    if len(rows)%len(ARMS):raise ValueError("unmatched query")
    result=[]
    for j in range(0,len(rows),len(ARMS)):
        rr=rows[j:j+len(ARMS)];v={r["arm"]:r for r in rr}
        if set(v)!=set(ARMS) or len({(r["seed"],r["n"],r["target"],r["noise"]) for r in rr})!=1:raise ValueError("unmatched native receipt")
        ref=rr[0];key=(ref["seed"],ref["target"] if ref["target"] is not None else f"novel:{j}")
        result.append((key,v))
    return result

@dataclass(frozen=True)
class Policy:
    primary:str
    agreement:str
    floor:float
    margin:float
    def select(self,v):
        r=v[self.primary];ids=r["top5"];scores=r["scores"]
        if not ids:return None
        gap=scores[0]-(scores[1] if len(scores)>1 else 0.)
        if scores[0]<self.floor or gap<=0 or gap<self.margin:return None
        if self.agreement!="none" and v[self.agreement]["top5"][:1]!=ids[:1]:return None
        return ids[0]

def evaluate(policy,obs):
    correct=wrong=false=0;bad=set();novel_bad=set();stored=set();novel=set();part={}
    for key,v in obs:
        ref=v["exact"];target=ref["target"];a=policy.select(v)
        k=part.setdefault(str(ref["noise"]),dict(n=0,correct=0,wrong=0,novel_false=0));k["n"]+=1
        if target is None:
            novel.add(key)
            if a is not None:false+=1;novel_bad.add(key);k["novel_false"]+=1
        else:
            stored.add(key)
            if a==target:correct+=1;k["correct"]+=1
            elif a is not None:wrong+=1;bad.add(key);k["wrong"]+=1
    return dict(correct=correct,wrong=wrong,novel_false=false,stored_samples=len(stored),novel_samples=len(novel),bad_stored_samples=len(bad),bad_novel_samples=len(novel_bad),by_noise=part)

def fit(cal):
    grid=[]
    for primary in ("soft2","soft4"):
        for agree in ("none","exact","soft2","soft4"):
            if agree==primary:continue
            for floor in (.3,.4,.5,.6,.7,.8,.9,1.,1.1):
                for margin in (.0,.025,.05,.1,.15,.2):
                    p=Policy(primary,agree,floor,margin);r=evaluate(p,cal);grid.append((p,r))
    feasible=[(p,r) for p,r in grid if not r["bad_stored_samples"] and not r["bad_novel_samples"]]
    if not feasible:raise ValueError("no calibratable policy")
    return max(feasible,key=lambda z:(z[1]["correct"],z[0].floor,z[0].margin,z[0].primary,z[0].agreement)),grid

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--calibration",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);cal=groups([json.loads(l) for l in a.calibration.read_text().splitlines()]);(policy,cm),grid=fit(cal)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"calibration.json").write_text(json.dumps(dict(policy=asdict(policy),metrics=cm,grid=[dict(policy=asdict(p),metrics=r) for p,r in grid]),indent=2,allow_nan=False)+"\n")
    runs=[run(seed,n,noises=(0.,.1,.2,.35),novel_n=64) for seed,n in ((1231,256),(1237,1024),(1249,4096))]
    rows=[r for s in runs for r in s.pop("rows")];obs=groups(rows)
    if {key[0] for key,_ in cal}&{key[0] for key,_ in obs}:raise RuntimeError("seed leakage")
    metrics=dict(calibrated=evaluate(policy,obs),fixed_soft4=evaluate(Policy("soft4","none",0.,.025),obs),fixed_exact=evaluate(Policy("exact","none",0.,.025),obs))
    (d/"summary.json").write_text(json.dumps(dict(policy=asdict(policy),calibration=cm,metrics=metrics,runs=runs),indent=2,allow_nan=False)+"\n")
    with (d/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    print(asdict(policy),cm,metrics)
if __name__=="__main__":main()
