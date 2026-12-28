#!/usr/bin/env python3
"""Matched raw native EOS failure localization using existing actual receipts."""
import argparse,json,statistics
from pathlib import Path
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--reports",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    def load(d):return [r for f in (2,3) for r in json.loads((a.reports/d/f"family_{f}.json").read_text())["rows"]]
    inputs=("context_address_scan_v271","context_address_adaptive_v285","context_native_veto_v295");arms=[load(d) for d in inputs]
    groups={}
    for name,rows in zip(("stock","adaptive","veto"),arms):
        for kind,rr in (("known",[r for r in rows if r["target_episode"] is not None]),("novel",[r for r in rows if r["target_episode"] is None])):
            raw=[x["raw"]["raw_decisions"][0] for x in rr];margins=[v["raw_eos"]["eos_margin"] for v in raw]
            groups[f"{name}:{kind}"]=dict(n=len(rr),eventful=sum(v["eventful"] for v in raw),raw_eos_top1=sum(v["argmax"]==v["raw_eos"]["eos_token_id"] for v in raw),median_margin=statistics.median(margins),min_margin=min(margins),max_margin=max(margins),completed_exact=sum(x["raw"]["completed_exact"] for x in rr))
    for x,y,z in zip(*arms,strict=True):
        if (x["prompt"],x["kind"],x["target_episode"])!=(y["prompt"],y["kind"],y["target_episode"]) or (x["prompt"],x["kind"],x["target_episode"])!=(z["prompt"],z["kind"],z["target_episode"]):raise RuntimeError("unmatched raw cases")
    s=dict(groups=groups,identical_raw_ids=sum(x["raw"]["decision_ids"]==y["raw"]["decision_ids"]==z["raw"]["decision_ids"] for x,y,z in zip(*arms)),source_receipts=list(inputs),actual_new_ticks=0,release_permitted=False)
    a.output_dir.mkdir(parents=True,exist_ok=True);(a.output_dir/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
