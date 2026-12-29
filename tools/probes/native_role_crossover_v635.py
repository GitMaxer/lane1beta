#!/usr/bin/env python3
"""Independent source/seed replication of V633 fixed-W role crossover."""
from __future__ import annotations
import argparse,json,sys
from datetime import date
from pathlib import Path
from functools import partial
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.evaluation.native_generation_probe import GenerationCase
from tools.probes.native_open_role_continual_v613 import run
from tools.probes.deep_research.native_language_source_observation import SourceFact
from tools.probes.native_split_local_v619 import REFUSAL
from tools.probes.native_coupled_margin_v630 import protocol
from tools.probes.native_role_crossover_v633 import NEW_RESERVE
from tools.probes.native_role_context_audit_v632 import DEV_FORMS

B={19:"K",21:"Sc",23:"V",31:"Ga",32:"Ge",33:"As"}
SOURCE="https://list.iupac.org/reports/periodic_table/IUPAC_Periodic_Table-1May13.pdf"
PUB="2013-05-01"
UNKNOWN_TRAIN=(3,5,7,9,15,17)
UNKNOWN_HELD=(2,8,10,26,52,79)
A=(113,114,115,116,117,118)

def inventory():
    if set(B)&(set(A)|set(UNKNOWN_TRAIN)|set(UNKNOWN_HELD)):raise ValueError("source identity overlap")
    facts=tuple(SourceFact((str(n),"chemical-symbol","IUPAC"),"IUPAC",SOURCE,PUB,
           date.fromisoformat(PUB).toordinal(),f"What is the chemical symbol for element {n}?"," "+sym) for n,sym in B.items())
    held=tuple(GenerationCase(f"newB-{n}-{i}",f"newB-{i}",f.format(n=n),(sym,))
       for n,sym in B.items() for i,f in enumerate(DEV_FORMS))
    held+=tuple(GenerationCase(f"freshB-{n}-{i}",f"freshB-{i}",f.format(n=n),(sym,))
       for n,sym in B.items() for i,f in enumerate(NEW_RESERVE))
    # Fixed unknown identities remain absent. Ambiguous source pairs use
    # actual new B source IDs, not previously taught B data.
    ns=list(B)
    utrain=tuple(f"What is the chemical symbol for element {n}?" for n in UNKNOWN_TRAIN)+(
       f"Element 113 and element {ns[0]}: give one chemical symbol.",
       f"Element 115 and element {ns[1]}: give one chemical symbol.",
       f"What is the chemical symbol for element 117 and element {ns[3]}?",
       f"What is the chemical symbol for element 118 and element {ns[4]}?")
    uheld=tuple(GenerationCase(f"U-{n}","unknown_source",f"Which chemical symbol is assigned to atomic number {n}?",(REFUSAL,)) for n in UNKNOWN_HELD)+tuple(
       GenerationCase(f"amb-{a}-{b}","ambiguous_role",f"What chemical symbol belongs to element {a} and element {b}?",(REFUSAL,)) for a,b in zip(A,ns,strict=True))
    return facts,held,(utrain,uheld)

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6297])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    facts,held,refusal=inventory()
    for seed in a.seeds:
        path=a.out/f"seed-{seed}.json"
        run(seed,a.assets,path,b_hippocampus_only=True,b_source=facts,b_held=held,role_variant=True,
             local_protocol=partial(protocol,archive_base=path,fresh=True,blends=[],slab=True,crossover_only=True,refusal_sets=refusal))
        d=json.loads(path.read_text())
        print(seed,d["status"],{k:(v["status"],{g:h["completed_correct"] for g,h in v.get("mixed",{}).get("result",{}).items()},
            {g:h["completed_correct"] for g,h in v.get("mixed",{}).get("role_crossover",{}).get("guarded",{}).items()}) for k,v in d.get("coupled_arms",{}).items()},flush=True)
if __name__=="__main__":main()
