#!/usr/bin/env python3
"""V28 actual native SLL post-acquisition gradient rehearsal comparator."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from tools.probes.deep_research_v_native_continual import make_core,cases_for
from ziwago.research.native_continual import capture_training_sequence,compute_projector_proposal,score_closed_loop
from ziwago.research.rehearsal_selection import select_rehearsal
from ziwago.organism.trainer_handoff import data_sha256


@torch.no_grad()
def run(seed):
    core=make_core(seed);loop=core.spiking_language_loop
    cases=cases_for(seed,train_families=5,holdout_families=3)
    old=tuple(capture_training_sequence(core,c) for c in cases["old"]["train"])
    old_w=compute_projector_proposal(loop,old)["candidate"];loop.w_projector.copy_(old_w)
    old_report=score_closed_loop(core,cases["old"]["holdout"],max_tokens=4)
    new=tuple(capture_training_sequence(core,c) for c in cases["new"]["train"])
    # Per category first two families reference; remaining three in
    # selection pool. Exclude all reference labels from subsequent fit.
    reference=tuple(new[i] for i in (0,1,5,6))
    pool=tuple(new[i] for i in (2,3,4,7,8,9))
    receipts=[];result={}
    for arm in ("random0","random1","random2","norm","alignment","diverse"):
        policy="random" if arm.startswith("random") else arm
        r=select_rehearsal(pool,reference,old_w,count=4,policy=policy,seed=seed*1009+int(arm[-1]) if arm.startswith("random") else seed)
        w=compute_projector_proposal(loop,old+r["captures"])["candidate"]
        loop.w_projector.copy_(w)
        groups={stage:score_closed_loop(core,cases[stage]["holdout"],max_tokens=4) for stage in ("old","new")}
        result[arm]=groups
        receipts.append(dict(arm=arm,**{k:v for k,v in r.items() if k!="captures"},w_sha256=data_sha256(w)))
    full=compute_projector_proposal(loop,old+pool)["candidate"];loop.w_projector.copy_(full)
    result["full_pool"]={stage:score_closed_loop(core,cases[stage]["holdout"],max_tokens=4) for stage in ("old","new")}
    return dict(seed=seed,old_acquisition_ticks=sum(c.physical_ticks for c in old),
                pool_acquisition_ticks=sum(c.physical_ticks for c in pool),reference_acquisition_ticks=sum(c.physical_ticks for c in reference),
                old_reference=old_report,receipts=receipts,reports=result,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[733,739,743]);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds):p.error("unique seeds")
    torch.set_num_threads(1);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);runs=[]
    for seed in a.seeds:
        r=run(seed);runs.append(r);(d/"raw.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n")
        print(seed,{arm:{k:v["exact"] for k,v in groups.items()} for arm,groups in r["reports"].items()},flush=True)
    s=dict(seeds=a.seeds,old_acquisition_ticks=sum(r["old_acquisition_ticks"] for r in runs),
           pool_acquisition_ticks=sum(r["pool_acquisition_ticks"] for r in runs),
           reference_acquisition_ticks=sum(r["reference_acquisition_ticks"] for r in runs),
           metrics={})
    for arm in runs[0]["reports"]:
        s["metrics"][arm]={g:{k:sum(r["reports"][arm][g][k] for r in runs) for k in ("cases","exact","first_correct","learned_eos","eventless","physical_ticks")} for g in ("old","new")}
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n")
if __name__=="__main__":main()
