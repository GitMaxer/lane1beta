#!/usr/bin/env python3
"""Actual candidate state-transition source gate, bounded rollback and retry."""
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
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6501])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    facts,held,refusal=inventory()
    for seed in a.seeds:
        path=a.out/f"seed-{seed}.json"
        run(seed,a.assets,path,b_hippocampus_only=True,b_source=facts,b_held=held,role_variant=True,scope_variant=True,evidence_variant=True,
             local_protocol=partial(protocol,archive_base=path,fresh=True,blends=[],slab=True,crossover_only=True,
                 refusal_sets=refusal,crossover_variant="scoped",retain_b4=True,
                 preview_mode="exact_summary",transaction_mode="compact",retention_dynamic_test=True,retention_admission_test=True))
        d=json.loads(path.read_text())
        print(seed,d["status"],{k:(v.get("state_admission_final",{}).get("admitted_candidates"),{g:q["completed_correct"] for g,q in v.get("state_admission_final",{}).get("role_crossover",{}).get("guarded",{}).items()}) for k,v in d.get("coupled_arms",{}).items()},flush=True)
if __name__=="__main__":main()
