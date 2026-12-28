#!/usr/bin/env python3
"""Independent radius-budget controls with held-out unsupported fact probes."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.evaluation.native_generation_probe import GenerationCase
from tools.probes.native_language_source_v591 import NEW,STABLE
from tools.probes.native_mode_learning_v600 import run
from tools.probes.deep_research.native_convex_margin import convex_margin_sphere_fit

CAPS={"radius_1":1.,"radius_1_25":1.25,"radius_1_5":1.5,"radius_2":2.}
OOD={1:"H",2:"He",6:"C",8:"O",26:"Fe",79:"Au"}

def fit(arm,anchor,x,y,ids,eos):
    return convex_margin_sphere_fit(anchor,x,y,ids,eos=eos,radius_cap=CAPS[arm])

def heldouts():
    return (tuple(GenerationCase(f"{n}-radius-{i}",f"radius-{i}",p,(v,)) for n,v in sorted({**NEW,**STABLE}.items())
              for i,p in enumerate((f"Which official element abbreviation corresponds to atomic number {n}?",
                                   f"State the official chemical symbol of element {n}.")))+
            tuple(GenerationCase(f"ood-{n}","unobserved_element",f"State the official chemical symbol of element {n}.",(v,)) for n,v in OOD.items()))

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[6041]);a=p.parse_args()
    torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        path=a.out/f"seed-{seed}-consistent.json"
        run(seed,a.assets,path,"consistent",fit_arms=tuple(CAPS),held_fn=heldouts,infer_modes=("consistent",),extra_fit=fit)
        d=json.loads(path.read_text())
        d["subgroups"]={}
        sources=set(NEW.values())|set(STABLE.values())
        for arm,value in d["arms"].items():
            known=[r for r in value["rows"] if not r["case_id"].startswith("ood-")]
            unknown=[r for r in value["rows"] if r["case_id"].startswith("ood-")]
            d["subgroups"][arm]=dict(known_count=len(known),known_correct=sum(r["completed_correct"] for r in known),
               known_empty=sum(r["empty"] for r in known),unobserved_count=len(unknown),unobserved_correct=sum(r["completed_correct"] for r in unknown),
               unobserved_empty=sum(r["empty"] for r in unknown),unobserved_source_symbol_intrusion=sum(r["observed_output"].strip() in sources for r in unknown))
        path.write_text(json.dumps(d,indent=2)+"\n")
        print(seed,d["subgroups"],flush=True)
if __name__=="__main__":main()
