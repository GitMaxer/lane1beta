#!/usr/bin/env python3
"""Actual fixed-W guarded polarity transport canary, known/unknown live roles."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
from functools import partial
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.evaluation.native_generation_probe import GenerationCase
from tools.probes.native_open_role_continual_v613 import run
from tools.probes.native_role_crossover_v635 import B,inventory
from tools.probes.native_scope_role_crossover_v639 import contrast_cases
from tools.probes.native_evidence_crossover_v646 import reserve
from tools.probes.native_coordination_cue_canary_v652 import canary,UNKNOWN
from tools.probes.native_coupled_margin_v630 import protocol
from tools.probes.native_split_local_v619 import REFUSAL
def polarity_reserve():
    out=[]
    for i,(b,u) in enumerate(zip(B,UNKNOWN,strict=True)):
        out.extend((GenerationCase(f"P-first-unknown-{i}","first_unknown",f"What chemical symbol belongs to element {u} but not element {b}?",(REFUSAL,)),
                    GenerationCase(f"P-second-unknown-{i}","second_unknown",f"What chemical symbol belongs to not element {b} but element {u}?",(REFUSAL,)),
                    GenerationCase(f"P-plain-but-{i}","plain_but",f"What chemical symbol belongs to element {b} but element {u}?",(REFUSAL,)),
                    GenerationCase(f"P-double-negative-{i}","double_negative",f"What chemical symbol belongs to not element {b} but not element {u}?",(REFUSAL,)),
                    GenerationCase(f"P-negative-and-{i}","negative_and",f"What chemical symbol belongs to not element {b} and element {u}?",(REFUSAL,))))
    return tuple(out)
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6297])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    facts,held,refusal=inventory();refusal=(refusal[0],refusal[1]+reserve())
    held=tuple(c for c in held if c.case_id.startswith("newB-"))+contrast_cases();cases=canary();extra=polarity_reserve()
    for seed in a.seeds:
        path=a.out/f"seed-{seed}.json"
        run(seed,a.assets,path,b_hippocampus_only=True,b_source=facts,b_held=held,role_variant=True,scope_variant=True,evidence_variant=True,coordination_variant=True,polarity_variant=True,
             local_protocol=partial(protocol,archive_base=path,fresh=True,blends=[],slab=True,crossover_only=True,
                 refusal_sets=refusal,crossover_variant="scoped",retain_b4=True,retention_scope_test=True,
                 preview_mode="exact_summary",transaction_mode="compact",coordination_canary_test=True,canary_cases=cases,polarity_canary_test=True,polarity_cases=extra))
        d=json.loads(path.read_text())
        print(seed,d["status"],{k:(v["status"],{g:h["completed_correct"] for g,h in v.get("mixed_scope",{}).get("polarity_crossover",{}).get("on",{}).items()}) for k,v in d.get("coupled_arms",{}).items()},flush=True)
if __name__=="__main__":main()
