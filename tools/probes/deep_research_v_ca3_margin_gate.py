#!/usr/bin/env python3
"""V51 actual native repeated CA3 observations, matched suppression control."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.storkey_ca3 import storkey_update
from ziwago.research.ca3_margin_gate import gated_storkey
from ziwago.organism.trainer_handoff import data_sha256
ARMS=("native_decay","storkey_slow","margin_gate","matched_random")

@torch.no_grad()
def run(seed,regime):
    g=torch.Generator().manual_seed(seed);cfg=HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64)
    src=DualHippocampus(cfg,input_dim=32,seed=seed).episodic
    proto=torch.randn(16,32,generator=g);patterns=[];receipts=[]
    for i in range(128):
        # Repeated regime includes actual repeated EC stimuli; drift
        # regime has distinct cue perturbations and new prototypes halfway.
        if regime=="repeated":x=proto[i%16][None]
        else:
            if i==64:proto=torch.randn(16,32,generator=g)
            x=proto[i%16][None]+.25*torch.randn(1,32,generator=g)
        before=src.tick_n;out=src.step(x,ach=.7,adenosine=.1,learn=False)
        if src.tick_n!=before+1:raise RuntimeError("native source clock mismatch")
        raw=torch.relu(src.dg_to_ca3_sparse(out.dg))*(.5+.5*.7)
        if not src._has_informative_ca3_pattern(raw):raise RuntimeError("noninformative native pattern")
        patterns.append(raw);receipts.append(dict(index=i,input_sha256=data_sha256(x),raw_sha256=data_sha256(raw)))
    target=torch.stack([src._binarize(p) for p in patterns]);owners={}
    schedule=[];write_rows=[]
    for arm in ("margin_gate","native_decay","storkey_slow","matched_random"):
        h=DualHippocampus(cfg,input_dim=32,seed=seed).episodic
        random_schedule=set(torch.randperm(len(patterns),generator=g)[:sum(schedule)].tolist()) if arm=="matched_random" else set()
        for i,raw in enumerate(patterns):
            w=h.w_ca3.clone();count=h.n_stored;h.reset_ca3_sequence();h.ca3_store(raw)
            if h.n_stored!=count+1 or h.w_ca3_seq.count_nonzero() or h.w_ca3_assoc.count_nonzero():raise RuntimeError("native store mismatch")
            decay=1.
            if count>=h.capacity:decay=h.capacity/(h.capacity+1.) if arm=="native_decay" else 4*h.capacity/(4*h.capacity+1.)
            xi=target[i];skip=False;local=None
            if arm=="native_decay":
                if not torch.equal(h.w_ca3,storkey_update(w,xi,decay=decay,strength=0.)):raise RuntimeError("native baseline mismatch")
            elif arm=="storkey_slow":h.w_ca3.copy_(storkey_update(w,xi,decay=decay))
            else:
                candidate,skip,local=gated_storkey(w,xi,decay=decay,forced_skip=i in random_schedule if arm=="matched_random" else None)
                h.w_ca3.copy_(candidate)
            if arm=="margin_gate":schedule.append(skip)
            write_rows.append(dict(seed=seed,regime=regime,arm=arm,index=i,suppressed=skip,local_margin=local,weight_rms=float(h.w_ca3.square().mean().sqrt())))
        owners[arm]=h
    assert sum(r["suppressed"] for r in write_rows if r["arm"]=="matched_random")==sum(schedule)
    rows=[]
    for noise in (0,8,16):
        cues=target.clone()
        for c in cues:
            if noise:c[torch.randperm(64,generator=g)[:noise]]*=-1
        for arm,h in owners.items():
            h._ach=.7;h.adenosine=.1;pred=h.ca3_retrieve(cues)
            exact=(pred==(target>0))
            for i in range(len(target)):
                rows.append(dict(seed=seed,regime=regime,arm=arm,index=i,age=127-i,noise_bits=noise,exact=bool(exact[i].all()),bit_accuracy=float(exact[i].float().mean())))
    return dict(seed=seed,regime=regime,actual_source_ticks=src.tick_n,native_writer_calls=128*len(ARMS),actual_batched_retrieval_calls=3*len(ARMS),unique_patterns=len(torch.unique(target,dim=0)),suppressed=sum(schedule),receipts=receipts,write_rows=write_rows,rows=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);runs=[run(s,r) for s in (1181,1187,1193,1201) for r in ("repeated","drift")]
    rows=[row for r in runs for row in r.pop("rows")];writes=[row for r in runs for row in r.pop("write_rows")]
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"receipts.json").write_text(json.dumps(dict(runs=runs,release_permitted=False),indent=2,allow_nan=False)+"\n")
    for name,data in (("rows",rows),("writes",writes)):
        with (d/f"{name}.jsonl").open("w") as f:
            for r in data:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for regime in ("repeated","drift"):
        for noise in (0,8,16):
            for arm in ARMS:
                v=[r for r in rows if (r["regime"],r["noise_bits"],r["arm"])==(regime,noise,arm)]
                metrics[f"{regime}:{noise}:{arm}"]=dict(n=len(v),exact=sum(r["exact"] for r in v),mean_bit_accuracy=sum(r["bit_accuracy"] for r in v)/len(v),old_exact=sum(r["exact"] for r in v if r["age"]>=64),recent_exact=sum(r["exact"] for r in v if r["age"]<64),suppressed=sum(w["suppressed"] for w in writes if w["regime"]==regime and w["arm"]==arm))
    (d/"summary.json").write_text(json.dumps(dict(metrics=metrics,counts={k:sum(r[k] for r in runs) for k in ("actual_source_ticks","native_writer_calls","actual_batched_retrieval_calls")},runs=[{k:v for k,v in r.items() if k!="receipts"} for r in runs]),indent=2,allow_nan=False)+"\n");print({k:v for k,v in metrics.items() if ":8:" in k})
if __name__=="__main__":main()
