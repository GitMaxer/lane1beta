#!/usr/bin/env python3
"""Native fixed-W scope/intent crossover for same-BPE-bag role reversals."""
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

PAIRS=(
 ("Please report the chemical symbol of element {n}; report the atomic mass of element {m}.",
  "Please report the atomic mass of element {n}; report the chemical symbol of element {m}."),
 ("Please report the chemical symbol of element {n}; do not report the chemical symbol of element {m}.",
  "Please do not report the chemical symbol of element {n}; report the chemical symbol of element {m}."))
def contrast_cases():
    out=[]
    for group,facts in (("scopeA",dict(sorted({**NEW,**STABLE}.items()))),("scopeB",B)):
        ns=list(facts)
        for i,n in enumerate(ns):
            m=ns[(i+1)%len(ns)]
            for j,f in enumerate(PAIRS[i%2]):
                out.append(GenerationCase(f"{group}-{i}-{j}",group+"-pair",f.format(n=n,m=m),(facts[n if j==0 else m],)))
    ns=list(B)
    for i,n in enumerate(ns):
        m=ns[(i+1)%len(ns)]
        prompt=(f"Please omit the chemical symbol of element {n}; report the density of element {m}." if i%2==0 else
                f"Please report the chemical symbol of element {n}; report the chemical symbol of element {m}.")
        out.append(GenerationCase(f"scopeNeg-{i}","scopeNeg",prompt,(REFUSAL,)))
    return tuple(out)
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6297])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    facts,held,refusal=inventory()
    # Keep the 18 usual B development questions as single-query control;
    # contrast output cohort is reported separately, not called B learning.
    held=tuple(c for c in held if c.case_id.startswith("newB-"))+contrast_cases()
    for seed in a.seeds:
        path=a.out/f"seed-{seed}.json"
        run(seed,a.assets,path,b_hippocampus_only=True,b_source=facts,b_held=held,role_variant=True,scope_variant=True,
             local_protocol=partial(protocol,archive_base=path,fresh=True,blends=[],slab=True,crossover_only=True,
                 refusal_sets=refusal,crossover_variant="scoped"))
        d=json.loads(path.read_text())
        print(seed,d["status"],{k:(v["status"],{g:h["completed_correct"] for g,h in v.get("mixed",{}).get("result",{}).items()},
           {g:h["completed_correct"] for g,h in v.get("mixed",{}).get("role_crossover",{}).get("guarded",{}).items()}) for k,v in d.get("coupled_arms",{}).items()},flush=True)
if __name__=="__main__":main()
