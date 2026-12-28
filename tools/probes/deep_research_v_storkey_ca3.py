#!/usr/bin/env python3
"""V46 bounded incremental CA3 candidate; actual DG/CA3 observations."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.storkey_ca3 import storkey_update
from ziwago.organism.trainer_handoff import data_sha256

ARMS=("native_decay","storkey_decay","hebb_no_decay","storkey_no_decay")
CHECKPOINTS=(8,16,32)

@torch.no_grad()
def run(seed,regime):
    cfg=HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64)
    g=torch.Generator().manual_seed(seed)
    collector=DualHippocampus(cfg,input_dim=32,seed=seed).episodic
    owners={a:DualHippocampus(cfg,input_dim=32,seed=seed).episodic for a in ARMS}
    prototypes=torch.randn(4,32,generator=g);observed=[];bipolar=[];rows=[];receipts=[]
    for i in range(max(CHECKPOINTS)):
        x=torch.randn(1,32,generator=g) if regime=="independent_ec" else prototypes[i%4][None]+.18*torch.randn(1,32,generator=g)
        before=collector.tick_n;out=collector.step(x,ach=.7,adenosine=.1,learn=False)
        if collector.tick_n!=before+1:raise RuntimeError("native source clock mismatch")
        # Actual native pre-recurrence CA3 population from same DG code
        # and exact waking ACh factor, before auto-association completion.
        raw=torch.relu(collector.dg_to_ca3_sparse(out.dg))*(.5+.5*.7)
        if not collector._has_informative_ca3_pattern(raw):raise RuntimeError("unobserved CA3 pattern")
        xi=collector._binarize(raw);observed.append(raw);bipolar.append(xi)
        receipts.append(dict(index=i,input_sha256=data_sha256(x),dg_sha256=data_sha256(out.dg),ca3_sha256=data_sha256(raw),bipolar_sha256=data_sha256(xi)))
        for arm,h in owners.items():
            before=h.w_ca3.clone();count=h.n_stored;h.reset_ca3_sequence()
            h.ca3_store(raw)
            if h.n_stored!=count+1 or h.w_ca3_seq.count_nonzero() or h.w_ca3_assoc.count_nonzero():raise RuntimeError("native write/isolated channel mismatch")
            decay=h.capacity/(h.capacity+1.) if count>=h.capacity and arm.endswith("_decay") and "no_decay" not in arm else 1.
            if arm!="native_decay":h.w_ca3.copy_(storkey_update(before,xi,decay=decay,strength=0. if arm.startswith("hebb") else 1.))
            # Strength-zero formula must match the actual native update.
            if arm=="native_decay" and not torch.equal(h.w_ca3,storkey_update(before,xi,decay=decay,strength=0.)):
                raise RuntimeError("matched Hebb reconstruction mismatch")
        if i+1 not in CHECKPOINTS:continue
        targets=torch.stack(bipolar);unique_count=len(torch.unique(targets,dim=0));sim=(targets@targets.T)/64
        off=sim[~torch.eye(len(targets),dtype=torch.bool)]
        for noise in (0,8,16):
            cues=targets.clone()
            for cue in cues:
                if noise:cue[torch.randperm(64,generator=g)[:noise]]*=-1
            for arm,h in owners.items():
                h._ach=.7;h.adenosine=.1
                w_before=h.w_ca3.clone();pred=h.ca3_retrieve(cues)
                if not torch.equal(w_before,h.w_ca3):raise RuntimeError("retrieval wrote auto weights")
                correct=pred==(targets>0)
                for k in range(len(targets)):
                    rows.append(dict(seed=seed,regime=regime,arm=arm,checkpoint=i+1,source_index=k,age=i-k,noise_bits=noise,
                        bit_accuracy=float(correct[k].float().mean()),exact=bool(correct[k].all()),cue_bit_accuracy=float((cues[k]==targets[k]).float().mean()),unique_patterns=unique_count,
                        offdiag_mean_cosine=float(off.mean()),offdiag_max_cosine=float(off.max()),native_retrieval_steps=h.ca3_metrics()["n_steps"],
                        weight_rms=float(h.w_ca3.square().mean().sqrt()),weight_sha256=data_sha256(h.w_ca3)))
    return dict(seed=seed,regime=regime,source_native_ticks=collector.tick_n,native_writer_calls=sum(h.n_stored for h in owners.values()),candidate_replacement_writes=3*len(bipolar),actual_ret_calls=len(ARMS)*len(CHECKPOINTS)*3,receipts=receipts,rows=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);runs=[run(s,r) for s in (1087,1091,1093,1097) for r in ("independent_ec","correlated_ec")]
    rows=[row for r in runs for row in r.pop("rows")];summary={}
    for regime in ("independent_ec","correlated_ec"):
        for ck in CHECKPOINTS:
            for noise in (0,8,16):
                for arm in ARMS:
                    v=[r for r in rows if (r["regime"],r["checkpoint"],r["noise_bits"],r["arm"])==(regime,ck,noise,arm)]
                    summary[f"{regime}:{ck}:{noise}:{arm}"]=dict(n=len(v),exact=sum(r["exact"] for r in v),mean_bit_accuracy=sum(r["bit_accuracy"] for r in v)/len(v),old_exact=sum(r["exact"] for r in v if r["age"]>=ck//2),recent_exact=sum(r["exact"] for r in v if r["age"]<ck//2))
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"raw.json").write_text(json.dumps(dict(runs=runs,rows=rows,release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"summary.json").write_text(json.dumps(dict(metrics=summary,source_native_ticks=sum(r["source_native_ticks"] for r in runs),native_writer_calls=sum(r["native_writer_calls"] for r in runs),candidate_replacement_writes=sum(r["candidate_replacement_writes"] for r in runs),actual_ret_calls=sum(r["actual_ret_calls"] for r in runs)),indent=2,allow_nan=False)+"\n")
    print({k:v for k,v in summary.items() if ":32:8:" in k})
if __name__=="__main__":main()
