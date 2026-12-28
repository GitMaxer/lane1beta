#!/usr/bin/env python3
"""V123 durable mixed-precision index on fresh actual SHD."""
from __future__ import annotations
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import DIM,DualHippocampus,HippocampusCfg,export_runtime_tree,load_runtime_tree,data_sha256
from tools.probes.deep_research_v_shd_native_memory import manifest,event_bins
from ziwago.research.causal_gain import normalize_stream
from ziwago.research.multimodal_assoc import AssociativeBank,key
from ziwago.research.certified_assoc_quant import CertifiedKeys
from ziwago.research.group_certified_keys import GroupCertifiedKeys
from ziwago.research.rotated_certified_keys import RotatedCertifiedKeys
from ziwago.research.adaptive_certified_keys import AdaptiveCertifiedKeys
from ziwago.research.adaptive_key_archive import pack,restore
MODES=("multimodal",)
METHODS=("nearest",)
KINDS=("base","fluctuation","dropout")
@torch.no_grad()
def capture(owner,snapshot,digest,x):
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=digest:raise RuntimeError("native source rollback")
    h=owner.episodic;r={}
    for t,v in enumerate(x):
        tick=owner.tick_n;sub=h.tick_n
        out=owner.tick(v,ach=.7,adenosine=.1,learn=False,token_event=bool(v.norm()))
        if owner.tick_n!=tick+1 or h.tick_n!=sub+1:raise RuntimeError("native physical tick mismatch")
        if t in (20,50):
            raw=torch.relu(h.dg_to_ca3_sparse(out.hippo.dg))*(.5+.5*.7)
            if h._has_informative_ca3_pattern(raw):
                r[t]=dict(raw=raw.clone(),bin=h._binarize(raw).clone(),ec=out.hippo.ec.clone(),dg=out.hippo.dg.clone(),ctx=h._context_ema.clone())
    return r
def make_key(r,mode):return key(r["bin"],r["ec"],r["dg"],r["raw"],r["ctx"],mode)
@torch.no_grad()
def run(path,ex,hashes,seed,out):
    cfg=HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=64);owner=DualHippocampus(cfg,input_dim=DIM,seed=seed);owner.laplace.reset_state();snapshot=export_runtime_tree(owner);base=data_sha256(snapshot)
    recv=DualHippocampus(cfg,input_dim=DIM,seed=seed).episodic;g=torch.Generator().manual_seed(seed+7);rng=np.random.default_rng(seed);items=[];inventory=[];rows=[];ticks=0;values=[];ktr={m:[] for m in MODES}
    import h5py
    with h5py.File(path/"shd_train.h5","r") as f:
        ids=[i for i in range(len(f["labels"])) if i not in ex]
        for idx in rng.permutation(ids):
            name=int(idx);x,total,cropped=event_bins(f["spikes/times"][name],f["spikes/units"][name]);h=data_sha256(x)
            row=dict(index=name,split="train",input_sha256=h,events=total,label=int(f["labels"][name]),speaker=int(f["extra/speaker"][name]))
            if h in hashes or cropped:row["role"]="excluded";inventory.append(row);continue
            hashes.add(h)
            fluct=1.+.1*torch.where(torch.rand(x.shape,generator=g)>.5,1.,-1.);drop=torch.randperm(DIM,generator=g)[:2];d=x.clone();d[:,drop]=0.
            views=dict(base=x,fluctuation=x*fluct,dropout=d);obs={}
            for k,v in views.items():
                a=normalize_stream(v,"channel_fast");obs[k]=capture(owner,snapshot,base,a);ticks+=len(a)
            if not all(t in obs["base"] for t in (20,50)):
                row["role"]="base_anchor_refused";inventory.append(row);continue
            try:keys={m:make_key(obs["base"][20],m) for m in MODES}
            except ValueError:row["role"]="base_key_refused";inventory.append(row);continue
            target=None
            if len(items)<30:
                target=len(items);v=obs["base"][50]["bin"].reshape(-1).float();values.append(v)
                for m in MODES:ktr[m].append(keys[m])
                count=recv.n_stored;recv.reset_ca3_sequence();recv.ca3_store_pair(obs["base"][20]["raw"],obs["base"][50]["raw"])
                if recv.n_stored!=count+1 or recv.w_ca3_seq.count_nonzero():raise RuntimeError("actual native pair receipt mismatch")
            row.update(role="stored" if target is not None else "unstored",identity=target,base_key_sha256={m:data_sha256(v) for m,v in keys.items()},base_later_sha256=data_sha256(obs["base"][50]["bin"]));inventory.append(row);items.append((name,target,obs))
            if len(items)==45:break
    if len(items)!=45 or recv.n_stored!=30:raise RuntimeError("insufficient actual pairs")
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=base:raise RuntimeError("source rollback failure")
    y=torch.stack(values);banks={m:AssociativeBank(torch.stack(ktr[m]),y) for m in MODES};native_receipts=0
    before=data_sha256((recv.w_ca3,recv.w_ca3_assoc,recv.w_ca3_seq));x=banks["multimodal"].x
    source=data_sha256(x);quant={"global8":CertifiedKeys(x,8),"group32":GroupCertifiedKeys(x,32)}
    original={};archives={}
    for c in (.05,.075,.1):
        a=AdaptiveCertifiedKeys(x,c);blob=pack(a,source);digest=hashlib.sha256(blob).hexdigest();name=f"adaptive{c}"
        (out/f"{seed}_{name}.bin").write_bytes(blob)
        r=restore((out/f"{seed}_{name}.bin").read_bytes(),digest,source)
        if pack(r,source)!=blob:raise RuntimeError("archive roundtrip failure")
        try:restore(blob[:-1]+bytes([blob[-1]^1]),digest,source)
        except ValueError:pass
        else:raise RuntimeError("tamper accepted")
        quant[name]=r;original[name]=a;archives[name]=dict(bytes=len(blob),sha256=digest,source_sha256=source)

    for name,target,obs in items:
        expected=(obs["base"][50]["bin"].reshape(-1)>0)
        distinct=not bool((y>0).eq(expected).all(-1).any())
        for kind,view in obs.items():
            if 20 not in view:continue
            k=view[20];native=recv.ca3_retrieve(k["bin"].reshape(1,-1)).bool()[0];native_receipts+=1
            def metrics(pred,identity=None,accept=True):
                return dict(exact=bool(torch.equal(pred,expected)),bit=float((pred==expected).float().mean()),target=target,identity=identity,accepted=accept,
                    false_exact_novel=bool(target is None and distinct and ((y>0)==pred).all(-1).any()),novel_distinct_target=bool(target is None and distinct))
            rows.append(dict(seed=seed,index=name,kind=kind,arm="native_ca3",**metrics(native)))
            for m,bank in banks.items():
                try:q=make_key(k,m)
                except ValueError:continue
                for meth in METHODS:
                    r=bank.predict(q,meth)
                    rows.append(dict(seed=seed,index=name,kind=kind,arm=f"{m}:{meth}",similarity=r["similarity"],margin=r["margin"],**metrics(r["pred"],r["identity"],r["accepted"])))
                for bits,index in quant.items():
                    r=index.select(q);ref=bank.predict(q,"nearest")
                    if bits in original and (r!=original[bits].select(q) or not all(torch.equal(a,b) for a,b in zip(index.bounds(q),original[bits].bounds(q),strict=True))):raise RuntimeError("restored bounds mismatch")
                    if r["status"]=="accept" and (not ref["accepted"] or r["identity"]!=ref["identity"]):raise RuntimeError("certification incorrect")
                    if r["status"]=="reject" and ref["accepted"]:raise RuntimeError("certified rejection incorrect")
                    pred=bank.y[r["identity"]]>0 if r["identity"] is not None else torch.zeros_like(expected)
                    rows.append(dict(seed=seed,index=name,kind=kind,arm=f"quant{bits}",certification=r["status"],reference_accepted=ref["accepted"],**metrics(pred,r["identity"],r["status"]=="accept")))
    if data_sha256((recv.w_ca3,recv.w_ca3_assoc,recv.w_ca3_seq))!=before:raise RuntimeError("native recall changed trained state")
    return dict(seed=seed,inventory=inventory,actual_source_ticks=ticks,actual_native_writes=recv.n_stored,actual_native_retrievals=native_receipts,banks={m:b.report() for m,b in banks.items()},quantized={b:q.report() for b,q in quant.items()},archives=archives,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex=set();hashes=set();prior=[]
    for p in sorted(a.prior_dir.glob("*/*.json")):
        if p.name not in ("raw.json","inventory.json") or p.parent==a.output_dir:continue
        z=json.loads(p.read_text());assets=z.get("asset_hashes") if isinstance(z,dict) else None
        if assets==m:rows=[r for r in z["inventory"] if r["split"]=="train"]
        elif isinstance(assets,dict) and assets.get("sound")==m:rows=[r for r in z["inventory"] if r["modality"]=="sound"]
        elif isinstance(assets,dict) and assets.get("shd")==m:rows=[r for r in z["rows"] if r["source"]=="shd_train"]
        else:continue
        ex.update(int(r["index"]) for r in rows);hashes.update(r.get("input_sha256",r.get("sha256")) for r in rows);prior.append(str(p))
    if len(prior)<15:raise RuntimeError("incomplete prior inventory")
    runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (2371,2377):
        r=run(a.assets,ex,hashes,seed,out);ex.update(x["index"] for x in r["inventory"]);rows.extend(r.pop("rows"));runs.append(r);print(seed,r["actual_source_ticks"],flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for arm in ("native_ca3","quantglobal8","quantgroup32","quantadaptive0.05","quantadaptive0.075","quantadaptive0.1")+tuple(f"{m}:{t}" for m in MODES for t in METHODS):
        for kind in KINDS:
            x=[r for r in rows if (r["arm"],r["kind"])==(arm,kind)];known=[r for r in x if r["target"] is not None];novel=[r for r in x if r["target"] is None]
            metrics[f"{arm}:{kind}"]=dict(stored=len(known),novel=len(novel),exact=sum(r["exact"] for r in known),mean_bit=sum(r["bit"] for r in known)/len(known),identity_correct=sum(r["identity"]==r["target"] for r in known),accepted_exact=sum(r["accepted"] and r["exact"] for r in known),accepted_wrong=sum(r["accepted"] and not r["exact"] for r in known),false_exact_novel=sum(r["false_exact_novel"] for r in novel),novel_accepted=sum(r["accepted"] for r in novel),novel_distinct_target=sum(r["novel_distinct_target"] for r in novel),uncertain=sum(r.get("certification")=="uncertain" for r in x),certified_reject=sum(r.get("certification")=="reject" for r in x),reference_accepted=sum(r.get("reference_accepted",False) for r in x))
    s=dict(metrics=metrics,counts={k:sum(r[k] for r in runs) for k in ("actual_source_ticks","actual_native_writes","actual_native_retrievals")},banks=runs[0]["banks"],quantized=runs[0]["quantized"],release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
