#!/usr/bin/env python3
"""Independent input-only cross-form anchoring reserve; no native outputs."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.probes import native_open_role_v611 as base
from tools.probes.deep_research.native_contextual_role import locate_role_crossform

RESERVE=("Which chemical abbreviation is assigned to atomic number {n}?",
         "State the abbreviation of element {n}, please.",
         "Atomic number {n}: what is its symbol?",
         "What is element {n} called symbolically?")
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6121,6123]);a=p.parse_args()
    torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    base.RESERVE=RESERVE;base.locate_role=locate_role_crossform
    for seed in a.seeds:
        r=base.audit(seed,a.assets);r["candidate"]="crossform_direct_bracketing";(a.out/f"seed-{seed}.json").write_text(json.dumps(r,indent=2)+"\n");print(seed,r["summary"],flush=True)
if __name__=="__main__":main()
