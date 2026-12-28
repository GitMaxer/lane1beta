#!/usr/bin/env python3
"""Frozen V313 method on a new independent native context owner."""
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_context_negative_teaching import run,metrics
from tools.probes.deep_research_v_public_bpe import check_assets
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--policy",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    weight=json.loads(a.policy.read_text())["weight"];r=run(a.assets,3,weight)
    (d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    s=dict(frozen=weight,actual_training_ticks=r["training_ticks"],actual_teacher_ticks=r["teacher_ticks"],actual_negative_ticks=r["negative_ticks"],reserve={k:metrics(v) for k,v in r["results"].items()},release_permitted=False);(d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
