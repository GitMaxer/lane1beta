#!/usr/bin/env python3
"""V53 native DHT tolerant quantizer similarity and novel false-accept."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.vector_dht_scan import retrieve as exact
from ziwago.research.soft_dht_scan import retrieve
from ziwago.research.dht_read_window import compile_window,current
from tools.probes.deep_research_v_shd_multimodal_identity import unique_margin
ARMS=("native_lsh","exact","soft2","soft4")

@torch.no_grad()
def run(seed,n,*,noises=(0.,.1,.35),novel_n=32):
    g=torch.Generator().manual_seed(seed);h=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=seed).episodic
    d=h.vsa_dht;items=[];clusters=torch.randn(32,32,generator=g)
    for i in range(n):
        out=h.step(clusters[i%32][None]+.5*torch.randn(1,32,generator=g),ach=.7,adenosine=.1,learn=False)
        ctx=h._context_ema.clone();ep=d.next_ep_id
        h.store_episode(out.ec,out.dg,out.ca3,error=.5,uncertainty=.3,context=ctx)
        items.append((ep,out.ec.clone(),out.dg.clone(),out.ca3.clone(),ctx))
    snap,receipt=compile_window(d);rows=[]
    def assess(q,target,noise):
        native=d.retrieve_multiprobe(q,ca1_mismatch=.3,top_k=5);base=exact(snap,q)
        if retrieve(snap,q,radius=1)!=base:raise RuntimeError("radius-one native full parity mismatch")
        results={"native_lsh":native,"exact":base,"soft2":retrieve(snap,q,radius=2),"soft4":retrieve(snap,q,radius=4)}
        for arm,r in results.items():
            ranks=r["top_episode_ids"];scores=r["top_scores"];selected=unique_margin(ranks,scores)
            rows.append(dict(seed=seed,n=n,target=target,noise=noise,arm=arm,top5=ranks,scores=scores,selected=selected))
    for ix in torch.randperm(n,generator=g)[:32].tolist():
        ep,ec,dg,ca3,ctx=items[ix]
        for noise in noises:
            if noise:
                e=ec+noise*torch.randn(ec.shape,generator=g);dg2=h.dg_code(e,track_usage=False);c=ca3+noise*torch.randn(ca3.shape,generator=g);context=ctx+noise*torch.randn(ctx.shape,generator=g)
                q=h.modality_codes(e,dg2,c,context=context)
            else:q=h.modality_codes(ec,dg,ca3,context=ctx)
            assess(q,ep,noise)
    # New physically observed EC inputs, never stored in DHT.
    for i in range(novel_n):
        out=h.step(torch.randn(1,32,generator=g),ach=.7,adenosine=.1,learn=False)
        assess(h.modality_codes(out.ec,out.dg,out.ca3,context=h._context_ema),None,"novel")
    if not current(d,receipt):raise RuntimeError("native DHT current receipt changed")
    return dict(seed=seed,actual_dht=n,actual_native_ticks=h.tick_n,rows=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);runs=[run(1223,256),run(1229,1024)];rows=[r for s in runs for r in s.pop("rows")];metrics={}
    for n in (256,1024):
        for noise in (0.,.1,.35,"novel"):
            for arm in ARMS:
                v=[r for r in rows if (r["n"],r["noise"],r["arm"])==(n,noise,arm)]
                metrics[f"{n}:{noise}:{arm}"]=dict(n=len(v),top1=sum(r["target"] is not None and bool(r["top5"]) and r["top5"][0]==r["target"] for r in v),
                    top5=sum(r["target"] in r["top5"] for r in v),accepted_correct=sum(r["target"] is not None and r["selected"]==r["target"] for r in v),
                    accepted_wrong=sum(r["selected"] is not None and r["selected"]!=r["target"] for r in v))
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"summary.json").write_text(json.dumps(dict(metrics=metrics,runs=runs),indent=2,allow_nan=False)+"\n")
    with (d/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    print(metrics)
if __name__=="__main__":main()
