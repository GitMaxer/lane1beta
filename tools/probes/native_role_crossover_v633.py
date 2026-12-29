#!/usr/bin/env python3
"""Fixed-W actual native generation crossover after unchanged V631 slab teaching."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
from functools import partial
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.evaluation.native_generation_probe import GenerationCase
from tools.probes.native_open_role_continual_v613 import run
from tools.probes.native_event_admission_v629 import new_facts,new_held,NEW_B
from tools.probes.native_coupled_margin_v630 import protocol

# Newly declared output-evaluation forms, not used in V632 input audit or source teaching.
NEW_RESERVE=("Please give the chemical symbol for atomic number {n}.",
             "Element numbered {n} is denoted by which symbol?",
             "Which abbreviation is assigned to atomic number {n}?")

def held():
    return new_held()+tuple(GenerationCase(f"freshB-{n}-{i}",f"freshB-{i}",p.format(n=n),(sym,))
       for n,sym in NEW_B.items() for i,p in enumerate(NEW_RESERVE))
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6295])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        path=a.out/f"seed-{seed}.json"
        run(seed,a.assets,path,b_hippocampus_only=True,b_source=new_facts(),b_held=held(),role_variant=True,
             local_protocol=partial(protocol,archive_base=path,fresh=True,blends=[],slab=True,crossover_only=True))
        d=json.loads(path.read_text())
        print(seed,d["status"],{k:(v["status"],{g:h["completed_correct"] for g,h in v.get("mixed",{}).get("result",{}).items()},
            {g:h["completed_correct"] for g,h in v.get("mixed",{}).get("role_crossover",{}).get("guarded",{}).items()}) for k,v in d.get("coupled_arms",{}).items()},flush=True)
if __name__=="__main__":main()
