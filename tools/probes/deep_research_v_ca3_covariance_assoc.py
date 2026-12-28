#!/usr/bin/env python3
"""V58 covariance-aware native CA3 revision, fresh controlled pair streams."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.ca3_delta_assoc import delta_assoc
from ziwago.research.ca3_covariance_assoc import CovarianceAssoc
from ziwago.organism.trainer_handoff import data_sha256
ARMS=("native_hebb","delta_full","cov_diag","cov_full","cov_surprise")
@torch.no_grad()
def run(seed,regime):
    g=torch.Generator().manual_seed(seed);cfg=HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64)
    source=DualHippocampus(cfg,input_dim=32,seed=seed).episodic
    owners={a:DualHippocampus(cfg,input_dim=32,seed=seed).episodic for a in ARMS}
    cov={a:CovarianceAssoc(64,a.split("_")[1]) for a in ARMS if a.startswith("cov_")}
    keys=torch.randn(24,32,generator=g);old=torch.randn(24,32,generator=g);new=torch.randn(8,32,generator=g)
    if regime=="correlated":
        keys=.35*keys+torch.randn(4,32,generator=g).repeat(6,1)
        old=.35*old+torch.randn(4,32,generator=g).repeat(6,1)
    observations=[];rows=[];latest={};original={};actual_ret=0
    def capture(x):
        tick=source.tick_n;out=source.step(x[None],ach=.7,adenosine=.1,learn=False)
        if source.tick_n!=tick+1:raise RuntimeError("native source clock mismatch")
        raw=torch.relu(source.dg_to_ca3_sparse(out.dg))*(.5+.5*.7)
        if not source._has_informative_ca3_pattern(raw):raise RuntimeError("native observation blank")
        return raw,source._binarize(raw)
    schedule=[(i,False) for i in range(24)]*2+[(i,True) for i in range(8)]*2
    for step,(i,revised) in enumerate(schedule):
        x,k=capture(keys[i]);y,v=capture(new[i] if revised else old[i])
        if i not in original:original[i]=(k.clone(),v.clone())
        latest[i]=(k.clone(),v.clone(),revised)
        observations.append(dict(step=step,key_id=i,revised=revised,key_sha256=data_sha256(k),target_sha256=data_sha256(v),key_raw_sha256=data_sha256(x),target_raw_sha256=data_sha256(y)))
        for arm,h in owners.items():
            w=h.w_ca3_assoc.clone();count=h.n_stored;h.reset_ca3_sequence();h.ca3_store_pair(x,y)
            if h.n_stored!=count+1 or h.w_ca3_seq.count_nonzero():raise RuntimeError("native pair count/isolation mismatch")
            native=(w+torch.outer(v,k).fill_diagonal_(0.)/64).clamp(-1,1)
            if not torch.equal(h.w_ca3_assoc,native):raise RuntimeError("native Hebb reconstruction mismatch")
            if arm=="delta_full":h.w_ca3_assoc.copy_(delta_assoc(w,k,v))
            elif arm.startswith("cov_"):h.w_ca3_assoc.copy_(cov[arm].step(w,k,v))
        if not all(torch.equal(h.w_ca3,owners["native_hebb"].w_ca3) for h in owners.values()):raise RuntimeError("autoassociation not matched")
        if step+1 not in (24,48,64):continue
        indexes=sorted(latest);ks=torch.stack([latest[j][0] for j in indexes]);vs=torch.stack([latest[j][1] for j in indexes]);oldvs=torch.stack([original[j][1] for j in indexes])
        same=(ks[:,None]==ks[None,:]).all(-1);unique=same.sum(-1)==1
        for noise in (0,8,16):
            cues=ks.clone()
            for cue in cues:
                if noise:cue[torch.randperm(64,generator=g)[:noise]]*=-1
            for arm,h in owners.items():
                h._ach=.7;h.adenosine=.1;before=data_sha256((h.w_ca3,h.w_ca3_assoc,h.w_ca3_seq))
                direct=cues@h.w_ca3_assoc.T;pred=h.ca3_retrieve(cues).bool();actual_ret+=1
                if before!=data_sha256((h.w_ca3,h.w_ca3_assoc,h.w_ca3_seq)):raise RuntimeError("retrieval changed matrix")
                for p,j in enumerate(indexes):
                    rows.append(dict(seed=seed,regime=regime,arm=arm,checkpoint=step+1,key_id=j,revised=latest[j][2],unique_key=bool(unique[p]),noise_bits=noise,direct_exact=bool(((direct[p]>0)==(vs[p]>0)).all()),direct_mse=float((direct[p]-vs[p]).square().mean()),native_exact=bool((pred[p]==(vs[p]>0)).all()),native_bit=float((pred[p]==(vs[p]>0)).float().mean()),old_target_exact=bool((pred[p]==(oldvs[p]>0)).all()),old_target_distinct=not torch.equal(vs[p],oldvs[p])))
    # Unstored, actual native source observations; report false exact
    # recognition only when the observed key is distinct from resident keys.
    novel_rows=[]
    for j in range(16):
        _,k=capture(torch.randn(32,generator=g))
        distinct=not bool((ks==k).all(-1).any())
        for arm,h in owners.items():
            p=h.ca3_retrieve(k[None]).bool()[0];actual_ret+=1
            novel_rows.append(dict(seed=seed,regime=regime,arm=arm,novel_index=j,distinct=distinct,false_exact_memory=bool(distinct and (p[None]==(vs>0)).all(-1).any())))
    return dict(seed=seed,regime=regime,source_native_ticks=source.tick_n,native_pair_calls=sum(h.n_stored for h in owners.values()),actual_native_retrieval_calls=actual_ret,covariance_bytes={a:c.state_bytes() for a,c in cov.items()},key_reobserved_exact=sum(torch.equal(latest[i][0],original[i][0]) for i in latest),observations=observations,rows=rows,novel_rows=novel_rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);runs=[run(s,r) for s in (1307,1319,1321,1327) for r in ("independent","correlated")]
    rows=[r for s in runs for r in s.pop("rows")];novel=[r for s in runs for r in s.pop("novel_rows")];metrics={}
    for regime in ("independent","correlated"):
        for ck in (24,48,64):
            for noise in (0,8,16):
                for arm in ARMS:
                    v=[r for r in rows if (r["regime"],r["checkpoint"],r["noise_bits"],r["arm"])==(regime,ck,noise,arm)]
                    revised=[r for r in v if r["revised"] and r["old_target_distinct"]]
                    metrics[f"{regime}:{ck}:{noise}:{arm}"]=dict(n=len(v),unique_key_n=sum(r["unique_key"] for r in v),direct_exact=sum(r["direct_exact"] for r in v),native_exact=sum(r["native_exact"] for r in v),native_mean_bit=sum(r["native_bit"] for r in v)/len(v),direct_mean_mse=sum(r["direct_mse"] for r in v)/len(v),revised_n=len(revised),revised_new_exact=sum(r["native_exact"] for r in revised),revised_old_exact=sum(r["old_target_exact"] for r in revised),protected_exact=sum(r["native_exact"] for r in v if not r["revised"]))
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"receipts.json").write_text(json.dumps(dict(runs=runs,release_permitted=False),indent=2,allow_nan=False)+"\n")
    for name,data in (("rows",rows),("novel",novel)):
        with (d/f"{name}.jsonl").open("w") as f:
            for r in data:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    (d/"summary.json").write_text(json.dumps(dict(metrics=metrics,counts={k:sum(r[k] for r in runs) for k in ("source_native_ticks","native_pair_calls","actual_native_retrieval_calls")},novel={f"{reg}:{arm}":dict(n=sum(r["distinct"] for r in novel if r["regime"]==reg and r["arm"]==arm),false=sum(r["false_exact_memory"] for r in novel if r["regime"]==reg and r["arm"]==arm)) for arm in ARMS for reg in ("independent","correlated")}),indent=2,allow_nan=False)+"\n");print({k:v for k,v in metrics.items() if ":64:8:" in k})
if __name__=="__main__":main()
