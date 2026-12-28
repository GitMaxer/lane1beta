#!/usr/bin/env python3
"""V60 conservative scalar recognition calibration on independent native owners."""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_ca3_kron_recognition import run,ARMS

def evaluate(rows,novel,arm,threshold,margin):
    r=[r for r in rows if r["arm"]==arm];n=[r for r in novel if r["arm"]==arm and r["distinct"]]
    accepted=wrong=obsolete=0;bad=set();old_bad=set();parts={}
    for x in r:
        true=x["correct_score"];neg=x["hard_negative_score"];old=x["old_score"];key=(x["seed"],x["regime"],x["key_id"])
        # Given pair score, compare to an actually observed alternative.
        # Hard negative margin upper bound uses true score; conservative
        # if a second distractor is closer than true.
        floor=max(neg,old if old is not None else -math.inf)
        ok=x["catalogue_unique_target"] and true>threshold and true-floor>margin
        false=neg>threshold and neg-true>margin
        stale=old is not None and old>threshold and old-true>margin
        accepted+=ok;wrong+=false;obsolete+=stale
        if false:bad.add(key)
        if stale:old_bad.add(key)
        p=parts.setdefault(str(x["noise_bits"]),dict(n=0,accepted=0,wrong_upper=0,obsolete_upper=0));p["n"]+=1;p["accepted"]+=ok;p["wrong_upper"]+=false;p["obsolete_upper"]+=stale
    # Novel maximum paired score: no known true competitor. Treat every
    # maximum above threshold as possibly accepted, regardless of margin.
    novel_upper=sum(x["max_score"]>threshold for x in n)
    return dict(n=len(r),positive_accepted=accepted,wrong_upper=wrong,obsolete_upper=obsolete,bad_samples=len(bad),obsolete_bad_samples=len(old_bad),novel_distinct_n=len(n),novel_false_upper=novel_upper,by_noise=parts)

def fit(rows,novel,arm):
    n=[x["max_score"] for x in novel if x["arm"]==arm and x["distinct"]]
    if not n:raise ValueError("distinct novel calibration required")
    base=max(n)
    # Strict > threshold; exact observed calibration maximum rejected.
    thresholds=sorted(set([base]+[x["correct_score"] for x in rows if x["arm"]==arm and x["correct_score"]>=base]+[max(x["correct_score"] for x in rows if x["arm"]==arm)+1.]))
    grid=[]
    for threshold in thresholds:
        for margin in (0.,.025,.05,.1,.2,.35):
            r=evaluate(rows,novel,arm,threshold,margin);grid.append((threshold,margin,r))
    feasible=[x for x in grid if not x[2]["wrong_upper"] and not x[2]["obsolete_upper"] and not x[2]["novel_false_upper"]]
    if not feasible:raise ValueError("no conservative verifier")
    return max(feasible,key=lambda x:(x[2]["positive_accepted"],x[0],x[1])),len(grid)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--calibration-dir",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);read=lambda n:[json.loads(x) for x in (a.calibration_dir/n).read_text().splitlines()]
    cal=read("rows.jsonl");cn=read("novel.jsonl");policies={}
    for arm in ARMS:
        (t,m,r),n=fit(cal,cn,arm);policies[arm]=dict(threshold=t,margin=m,calibration=r,grid_count=n)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"calibration.json").write_text(json.dumps(policies,indent=2,allow_nan=False)+"\n")
    runs=[run(s,r) for s in (1399,1409,1423,1427) for r in ("independent","correlated")]
    rows=[r for s in runs for r in s.pop("rows")];novel=[r for s in runs for r in s.pop("novel")]
    if {r["seed"] for r in cal}&{r["seed"] for r in rows}:raise RuntimeError("seed leakage")
    metrics={arm:evaluate(rows,novel,arm,p["threshold"],p["margin"]) for arm,p in policies.items()}
    for name,data in (("rows",rows),("novel",novel)):
        with (d/f"{name}.jsonl").open("w") as f:
            for r in data:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    (d/"summary.json").write_text(json.dumps(dict(metrics=metrics,policies=policies,counts={k:sum(r[k] for r in runs) for k in ("actual_source_ticks","native_pair_calls","native_retrieval_calls","erase_calls","matched_repeat_calls")}),indent=2,allow_nan=False)+"\n");print(metrics)
if __name__=="__main__":main()
