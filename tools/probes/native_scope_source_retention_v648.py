#!/usr/bin/env python3
"""Retain actual B4 role-conditioned source traces during matched uncertainty teaching."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
from functools import partial
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.evaluation.native_generation_probe import GenerationCase
from tools.probes.native_open_role_continual_v613 import run
from tools.probes.native_language_source_v591 import NEW,STABLE
from tools.probes.native_role_crossover_v635 import B,inventory
from tools.probes.native_coupled_margin_v630 import protocol
from tools.probes.native_split_local_v619 import REFUSAL

from tools.probes.native_scope_role_crossover_v639 import contrast_cases

# Separate never-trained U identities and unseen clause surface forms.
NEW_U=(1,4,6,11,12,13)
def reserve():
    out=[]
    ns=list(B)
    for i,n in enumerate(NEW_U):
        m=ns[i]
        out.append(GenerationCase(f"newU-{n}","fresh_unknown",f"Which chemical symbol corresponds to atomic number {n}?",(REFUSAL,)))
        out.append(GenerationCase(f"newAmb-{n}","fresh_ambiguity",f"Please report the chemical symbol of element {m}; give the chemical symbol for element {n}.",(REFUSAL,)))
    return tuple(out)
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6297])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    facts,held,refusal=inventory()
    refusal=(refusal[0],refusal[1]+reserve())
    # Keep the 18 usual B development questions as single-query control;
    # contrast output cohort is reported separately, not called B learning.
    held=tuple(c for c in held if c.case_id.startswith("newB-"))+contrast_cases()
    for seed in a.seeds:
        path=a.out/f"seed-{seed}.json"
        run(seed,a.assets,path,b_hippocampus_only=True,b_source=facts,b_held=held,role_variant=True,scope_variant=True,evidence_variant=True,
             local_protocol=partial(protocol,archive_base=path,fresh=True,blends=[],slab=True,crossover_only=True,
                 refusal_sets=refusal,crossover_variant="scoped",retain_b4=True,retention_scope_test=True,preview_mode="exact_summary",transaction_mode="compact"))
        d=json.loads(path.read_text())
        print(seed,d["status"],{k:(v["status"],{g:h["completed_correct"] for g,h in v.get("mixed_scope",{}).get("result",{}).items()},
           {g:h["completed_correct"] for g,h in v.get("mixed_scope",{}).get("role_crossover",{}).get("guarded",{}).items()}) for k,v in d.get("coupled_arms",{}).items()},flush=True)
if __name__=="__main__":main()
