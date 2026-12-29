#!/usr/bin/env python3
"""Fresh owner acquisition retention localization: projector x physiology."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
from functools import partial
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.probes.native_open_role_continual_v613 import run
from tools.probes.native_source_cue_replication_v650 import inventory
from tools.probes.native_coupled_margin_v630 import protocol
def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[6501]);p.add_argument("--arm",choices=("stock","scope","canonical"),default="stock")
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    facts,held,refusal=inventory()
    for seed in a.seeds:
        path=a.out/f"seed-{seed}.json"
        run(seed,a.assets,path,b_hippocampus_only=True,b_source=facts,b_held=held,role_variant=True,scope_variant=True,evidence_variant=True,
             local_protocol=partial(protocol,archive_base=path,fresh=True,blends=[],slab=True,crossover_only=True,
                 refusal_sets=refusal,crossover_variant="scoped",retain_b4=True,retention_scope_test=True,
                 preview_mode="exact_summary",transaction_mode="compact",owner_crossover_test=True,owner_crossover_arm=a.arm))
        d=json.loads(path.read_text())
        print(seed,d["status"],{k:{cell:{g:v["completed_correct"] for g,v in c["result"].items()} for cell,c in r.get("mixed_"+a.arm,{}).get("owner_crossover",{}).get("cells",{}).items()} for k,r in d.get("coupled_arms",{}).items()},flush=True)
if __name__=="__main__":main()
