#!/usr/bin/env python3
"""Independent full-vocabulary target-blind source panel for convex margin."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.evaluation.native_generation_probe import GenerationCase
from tools.probes.native_language_source_v591 import NEW,STABLE
from tools.probes.native_mode_learning_v600 import run
from tools.probes.deep_research.native_convex_margin import convex_margin_sphere_fit

def fit(arm,anchor,x,y,ids,eos):
    if arm!="convex_uniform_margin":raise ValueError("unapproved arm")
    return convex_margin_sphere_fit(anchor,x,y,ids,eos=eos)

def heldouts():
    return tuple(GenerationCase(f"{n}-convex-{i}",f"convex-{i}",p,(v,)) for n,v in sorted({**NEW,**STABLE}.items())
         for i,p in enumerate((f"Name the official symbol used for element number {n}.",
                              f"Atomic number {n} has which chemical symbol?")))

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[6021]);p.add_argument("--modes",nargs="+",default=["consistent"],choices=["native","consistent"])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        for mode in a.modes:
            path=a.out/f"seed-{seed}-{mode}.json"
            run(seed,a.assets,path,mode,fit_arms=("convex_uniform_margin",),held_fn=heldouts,infer_modes=("consistent",),extra_fit=fit)
            d=json.loads(path.read_text());print(seed,mode,d["status"],d["fit"]["convex_uniform_margin"]["primal_margin_lower"],
            d["fit"]["convex_uniform_margin"]["dual_margin_upper"],[(k,v["completed_correct"],v["empty"]) for k,v in d["arms"].items()],flush=True)
if __name__=="__main__":main()
