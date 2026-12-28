#!/usr/bin/env python3
"""V237 frozen visual source drive dispatch on actual wide acoustic reserve."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_wide_compact_active_drive import event_bins,DIM
from tools.probes.deep_research_v_shd_native_memory import manifest
from tools.probes.deep_research_v_causal_delay_motif import prior_exclusions
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse,SPARSE_INPUT_THRESHOLD
from ziwago.research.compact_only_synapse import CompactOnlySynapse
from ziwago.research.compact_active_drive import compact_active_drive
from ziwago.organism.trainer_handoff import data_sha256
WIDTHS=(64,256,512)
def bucket(n):
    if n==0:return "zero"
    if n<.05*DIM:return "tiny"
    if n<.15*DIM:return "small"
    if n<int(.35*DIM):return "medium"
    return "full"
@torch.no_grad()
def run(path,ex,seed,policy):
    rng=np.random.default_rng(seed);inv=[];streams=[];rows=[]
    import h5py
    with h5py.File(path/"shd_train.h5","r") as f:
        ids=[i for i in range(len(f["labels"])) if i not in ex["train"]]
        for name in rng.permutation(ids):
            name=int(name);x,rc=event_bins(f["spikes/times"][name],f["spikes/units"][name])
            if rc["cropped"]:continue
            role="reserve";inv.append(dict(index=name,split="train",events=rc["events"],input_sha256=data_sha256(x),speaker=int(f["extra/speaker"][name]),role=role));streams.append((name,role,x))
            if len(streams)==12:break
    for width in WIDTHS:
        times={}
        for name,role,x in streams:
            a=GenesisSynapse(DIM,width,USSynapseCfg(density=.25),seed=seed);b=GenesisSynapse(DIM,width,USSynapseCfg(density=.25),seed=seed)
            for s in (a,b):s.externally_clocked=True;s.learning_enabled=False;s.glutamine_rate=16.
            owner=CompactOnlySynapse(b);stats={}
            for i,p in enumerate(x):
                q=p[None];n=int((p.abs()>SPARSE_INPUT_THRESHOLD).sum());bk=bucket(n);ref=a.drive(q);ns={}
                # Two timed exact alternatives on same read-only state, order randomized.
                for method in rng.permutation(("full","active")):
                    method=str(method);start=time.perf_counter_ns()
                    val=b.drive(q) if method=="full" else compact_active_drive(owner,q)[0]
                    ns[method]=time.perf_counter_ns()-start
                    if not torch.equal(ref.view(torch.int32),val.view(torch.int32)):raise RuntimeError("actual compact dispatch parity")
                if role=="calibration":times.setdefault(bk,[]).append(ns)
                else:
                    # Actually execute the frozen policy; include bucket computation cost.
                    start=time.perf_counter_ns();sel=bucket(int((p.abs()>SPARSE_INPUT_THRESHOLD).sum()));method=policy[width].get(sel,"full")
                    actual=b.drive(q) if method=="full" else compact_active_drive(owner,q)[0];actual_ns=time.perf_counter_ns()-start
                    if not torch.equal(ref.view(torch.int32),actual.view(torch.int32)):raise RuntimeError("actual selected path parity")
                    stats.setdefault(bk,dict(n=0,full=0,active=0,dispatch=0,oracle=0))
                    st=stats[bk];st["n"]+=1;st["full"]+=ns["full"];st["active"]+=ns["active"];st["dispatch"]+=actual_ns;st["oracle"]+=min(ns.values())
                pre=p.clamp(0,.35);a.advance_time(1.,s_pre=pre,decay_weights=False,plasticity_enabled=False);owner.advance(1.,pre)
                if not torch.equal(a.u_syn.view(torch.int32),owner.audit_resource().view(torch.int32)):raise RuntimeError("actual native resource parity")
            owner.close()
            if role=="calibration":
                policy[width]={k:("active" if k!="full" and np.median([v["active"] for v in vv])<np.median([v["full"] for v in vv]) else "full") for k,vv in times.items()}
            else:rows.append(dict(seed=seed,index=name,width=width,stats=stats))
    return dict(seed=seed,inventory=inv,policy=policy,actual_native_ticks=sum(len(x) for _,_,x in streams)*len(WIDTHS)*2,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--source-policy",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[]
    policy={int(k):v for k,v in json.loads(a.source_policy.read_text())["policies"][0].items()}
    for seed in (3931,3943):
        r=run(a.assets,ex,seed,policy);rows.extend(r.pop("rows"));runs.append(r);ex["train"].update(i["index"] for i in r["inventory"]);print(seed,r["policy"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    metrics={}
    for width in WIDTHS:
        r=[x["stats"] for x in rows if x["width"]==width];metrics[width]={k:sum(v[k] for s in r for v in s.values()) for k in ("n","full","active","dispatch","oracle")}
    s=dict(metrics=metrics,policies=[r["policy"] for r in runs],actual_native_ticks=sum(r["actual_native_ticks"] for r in runs),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
