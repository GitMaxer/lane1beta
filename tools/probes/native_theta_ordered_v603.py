#!/usr/bin/env python3
"""Two orthogonal candidate mechanisms: ordered input + physical theta dwell."""
import argparse,json,sys
from functools import partial
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.probes.native_source_causal_v598 import run
from tools.probes.native_theta_dwell_v601 import probe

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6031])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        path=a.out/f"seed-{seed}.json"
        run(seed,a.assets,path,training_query_mode="consistent",probe_fn=partial(probe,query_mode="consistent",dwell_options=(0,2,4,8)))
        d=json.loads(path.read_text());print(seed,d["status"],len(d["queries"]),d["query_ticks"],flush=True)
if __name__=="__main__":main()
