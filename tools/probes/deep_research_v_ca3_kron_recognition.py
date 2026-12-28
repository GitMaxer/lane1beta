#!/usr/bin/env python3
"""V59 actual CA3 observed-pair scalar recognition, explicit revision erase."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.ca3_delta_assoc import delta_assoc
from ziwago.research.ca3_kron_recognition import kron_update,score
from ziwago.organism.trainer_handoff import data_sha256
ARMS=("native_hebb","delta","kron_positive","kron_repeat_control","kron_erase")

@torch.no_grad()
def run(seed,regime):
    g=torch.Generator().manual_seed(seed);cfg=HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64)
    source=DualHippocampus(cfg,input_dim=32,seed=seed).episodic
    owners={a:DualHippocampus(cfg,input_dim=32,seed=seed).episodic for a in ARMS}
    keys=torch.randn(24,32,generator=g);old=torch.randn(24,32,generator=g);new=torch.randn(8,32,generator=g)
    if regime=="correlated":
        keys=.35*keys+torch.randn(4,32,generator=g).repeat(6,1)
        old=.35*old+torch.randn(4,32,generator=g).repeat(6,1)
    def capture(x):
        tick=source.tick_n;out=source.step(x[None],ach=.7,adenosine=.1,learn=False)
        if source.tick_n!=tick+1:raise RuntimeError("native clock mismatch")
        raw=torch.relu(source.dg_to_ca3_sparse(out.dg))*(.5+.5*.7)
        if not source._has_informative_ca3_pattern(raw):raise RuntimeError("native observation blank")
        return raw,source._binarize(raw)
    latest={};original={};receipts=[];erase_calls=repeat_calls=0
    schedule=[(i,False) for i in range(24)]*2+[(i,True) for i in range(8)]*2
    for step,(i,revised) in enumerate(schedule):
        x,k=capture(keys[i]);y,v=capture(new[i] if revised else old[i])
        if i not in original:original[i]=(k.clone(),v.clone())
        prev=latest.get(i)
        receipts.append(dict(step=step,key_id=i,revised=revised,key_sha256=data_sha256(k),target_sha256=data_sha256(v),old_pair_sha256=data_sha256(prev) if prev else None))
        for arm,h in owners.items():
            w=h.w_ca3_assoc.clone();count=h.n_stored;h.reset_ca3_sequence();h.ca3_store_pair(x,y)
            if h.n_stored!=count+1 or h.w_ca3_seq.count_nonzero():raise RuntimeError("native pair count/isolation mismatch")
            if arm=="delta":h.w_ca3_assoc.copy_(delta_assoc(w,k,v))
            elif arm.startswith("kron"):
                # Erase only explicitly superseded observed predecessor,
                # not an inferred target from the candidate itself.
                changed=revised and prev is not None and not torch.equal(prev[1],v)
                if arm=="kron_erase" and changed:
                    w=kron_update(w,prev[0],prev[1],target=0.);erase_calls+=1
                w=kron_update(w,k,v)
                if arm=="kron_repeat_control" and changed:
                    w=kron_update(w,k,v);repeat_calls+=1
                h.w_ca3_assoc.copy_(w)
        latest[i]=(k.clone(),v.clone())
    assert erase_calls==repeat_calls
    ids=sorted(latest);ks=torch.stack([latest[j][0] for j in ids]);vs=torch.stack([latest[j][1] for j in ids])
    rows=[];native_rows=[]
    for noise in (0,8,16):
        cues=ks.clone()
        for cue in cues:
            if noise:cue[torch.randperm(64,generator=g)[:noise]]*=-1
        for arm,h in owners.items():
            h._ach=.7;h.adenosine=.1;raw=h.ca3_retrieve(cues).bool()
            for p,j in enumerate(ids):
                true=vs[p];q=cues[p];w=h.w_ca3_assoc
                correct=score(w,q,true);neg=[]
                for l,v in enumerate(vs):
                    if not torch.equal(v,true):neg.append(score(w,q,v))
                negative=max(neg) if neg else None
                obsolete=original[j][1];changed=not torch.equal(obsolete,true)
                oldscore=score(w,q,obsolete) if changed else None
                rows.append(dict(seed=seed,regime=regime,arm=arm,key_id=j,noise_bits=noise,correct_score=correct,hard_negative_score=negative,
                    old_score=oldscore,revised=changed,catalogue_unique_target=int((vs==true).all(-1).sum())==1,
                    pair_rank_correct=negative is not None and correct>negative,strict_revision=changed and correct>oldscore,native_exact=bool((raw[p]==(true>0)).all())))
    novel=[]
    for j in range(16):
        _,k=capture(torch.randn(32,generator=g));distinct=not bool((ks==k).all(-1).any())
        for arm,h in owners.items():
            best=max(score(h.w_ca3_assoc,k,v) for v in vs)
            novel.append(dict(seed=seed,regime=regime,arm=arm,index=j,distinct=distinct,max_score=best))
    return dict(seed=seed,regime=regime,actual_source_ticks=source.tick_n,native_pair_calls=sum(h.n_stored for h in owners.values()),native_retrieval_calls=3*len(ARMS),erase_calls=erase_calls,matched_repeat_calls=repeat_calls,receipts=receipts,rows=rows,novel=novel)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);runs=[run(s,r) for s in (1361,1367,1373,1381) for r in ("independent","correlated")]
    rows=[r for s in runs for r in s.pop("rows")];novel=[r for s in runs for r in s.pop("novel")];metrics={}
    for reg in ("independent","correlated"):
        for noise in (0,8,16):
            for arm in ARMS:
                v=[r for r in rows if (r["regime"],r["noise_bits"],r["arm"])==(reg,noise,arm)]
                rev=[r for r in v if r["revised"]];metrics[f"{reg}:{noise}:{arm}"]=dict(n=len(v),catalogue_unique_target=sum(r["catalogue_unique_target"] for r in v),pair_rank_correct=sum(r["pair_rank_correct"] for r in v),native_exact=sum(r["native_exact"] for r in v),rev_n=len(rev),rev_correct_gt_old=sum(r["strict_revision"] for r in rev),mean_true_score=sum(r["correct_score"] for r in v)/len(v),mean_hard_negative=sum(r["hard_negative_score"] for r in v)/len(v))
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"receipts.json").write_text(json.dumps(dict(runs=runs,release_permitted=False),indent=2,allow_nan=False)+"\n")
    for name,data in (("rows",rows),("novel",novel)):
        with (d/f"{name}.jsonl").open("w") as f:
            for r in data:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    (d/"summary.json").write_text(json.dumps(dict(metrics=metrics,counts={k:sum(r[k] for r in runs) for k in ("actual_source_ticks","native_pair_calls","native_retrieval_calls","erase_calls","matched_repeat_calls")}),indent=2,allow_nan=False)+"\n");print({k:v for k,v in metrics.items() if ":8:" in k})
if __name__=="__main__":main()
