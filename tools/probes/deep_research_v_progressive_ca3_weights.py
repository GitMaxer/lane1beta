#!/usr/bin/env python3
"""V133 actual native recurrent CA3 progressive compact weights on fresh N-MNIST."""
from __future__ import annotations
import argparse,json,sys,zipfile,hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_shd_native_memory import DIM,DualHippocampus,HippocampusCfg,export_runtime_tree,load_runtime_tree,data_sha256
from tools.probes.deep_research_v_nmnist_transfer import manifest
from ziwago.research.nmnist_events import event_bins
from ziwago.research.causal_gain import normalize_stream
from ziwago.research.multimodal_assoc import AssociativeBank,key
from ziwago.research.ca3_masked_assoc import masked_ridge
from ziwago.research.certified_ca3_weights import QuantizedWeight,certify
from ziwago.research.progressive_ca3_weights import ProgressiveWeight
MODES=("binary","continuous","multimodal")
METHODS=("nearest",)
ARMS=("fp32","int8","int4","int6")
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
def run(path,ex,hashes,seed):
    cfg=HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=64);owner=DualHippocampus(cfg,input_dim=DIM,seed=seed);owner.laplace.reset_state();snapshot=export_runtime_tree(owner);base=data_sha256(snapshot)
    recv=DualHippocampus(cfg,input_dim=DIM,seed=seed).episodic;g=torch.Generator().manual_seed(seed+7);rng=np.random.default_rng(seed);items=[];inventory=[];rows=[];ticks=0;values=[];ktr={m:[] for m in MODES}
    with zipfile.ZipFile(path/"Train.zip") as f:
        ids=[n for n in sorted(f.namelist()) if n.endswith(".bin") and n not in ex]
        for name in rng.permutation(ids):
            name=str(name);raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rec=event_bins(raw)
            row=dict(index=name,sha256=h,events=rec["events"],label=int(name.split("/")[1]))
            if h in hashes or rec["cropped"]:row["role"]="excluded";inventory.append(row);continue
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
    before=data_sha256((recv.w_ca3,recv.w_ca3_assoc,recv.w_ca3_seq))
    original_auto=recv.w_ca3.clone();original_assoc=recv.w_ca3_assoc.clone()
    cue_matrix=torch.stack([obs["base"][20]["bin"].reshape(-1) for _,_,obs in items[:30]])
    masked=masked_ridge(cue_matrix,y)
    assert masked.diag().count_nonzero()==0 and masked.abs().max()<=1
    qweights={b:(QuantizedWeight(.25*original_auto,b),QuantizedWeight(masked,b)) for b in (8,4)}
    qweights[6]=(ProgressiveWeight(.25*original_auto),ProgressiveWeight(masked))
    storage={b:sum(q.bytes() for q in v) for b,v in qweights.items()}
    storage["fp32"]=(original_auto.numel()+masked.numel())*4
    variants={"fp32":(.25*original_auto,masked),**{f"int{b}":(a.unpack(),w.unpack()) for b,(a,w) in qweights.items()}}
    drive_error={a:float((cue_matrix@w.T-y).abs().mean()) for a,(_,w) in variants.items()}
    for name,target,obs in items:
        expected=(obs["base"][50]["bin"].reshape(-1)>0)
        distinct=not bool((y>0).eq(expected).all(-1).any())
        for kind,view in obs.items():
            if 20 not in view:continue
            k=view[20]
            def metrics(pred,identity=None,accept=True):
                return dict(exact=bool(torch.equal(pred,expected)),bit=float((pred==expected).float().mean()),target=target,identity=identity,accepted=accept,
                    false_exact_novel=bool(target is None and distinct and ((y>0)==pred).all(-1).any()),novel_distinct_target=bool(target is None and distinct))
            try:ref=banks["multimodal"].predict(make_key(k,"multimodal"),"nearest")
            except ValueError:ref=None
            cue=k["bin"].reshape(1,-1);baseline=None
            for arm,(wa,ws) in variants.items():
                recv.w_ca3.copy_(wa);recv.w_ca3_assoc.copy_(ws)
                native=recv.ca3_retrieve(cue).bool()[0];native_receipts+=1
                cert=False;bits=0
                if arm=="fp32":baseline=native.clone();cert=True;bits=64
                else:
                    b=int(arm[3:]);r=certify(cue,*qweights[b],recv.w_ca3_seq,recv.last_ca3_metrics["n_steps"])
                    if not torch.equal(r["pred"][0],native):raise RuntimeError("shadow quantized recurrence mismatch")
                    cert=bool(r["certified"][0]);bits=int(r["certified_bits"][0])
                    if cert and not torch.equal(native,baseline):raise RuntimeError("certified recurrence disagreement")
                accepted=ref is not None and ref["accepted"] and torch.equal(native,ref["pred"])
                rows.append(dict(seed=seed,index=name,kind=kind,arm=arm,certified=cert,certified_bits=bits,raw_fp32_equal=bool(torch.equal(native,baseline)),**metrics(native,ref["identity"] if ref else None,accepted)))
            for m,bank in banks.items():
                try:q=make_key(k,m)
                except ValueError:continue
                for meth in METHODS:
                    r=bank.predict(q,meth)
                    rows.append(dict(seed=seed,index=name,kind=kind,arm=f"{m}:{meth}",similarity=r["similarity"],margin=r["margin"],**metrics(r["pred"],r["identity"],r["accepted"])))
    recv.w_ca3.copy_(original_auto);recv.w_ca3_assoc.copy_(original_assoc)
    if data_sha256((recv.w_ca3,recv.w_ca3_assoc,recv.w_ca3_seq))!=before:raise RuntimeError("native recall changed trained state")
    return dict(seed=seed,inventory=inventory,actual_source_ticks=ticks,actual_native_writes=recv.n_stored,actual_native_retrievals=native_receipts,banks={m:b.report() for m,b in banks.items()},drive_error=drive_error,weight_storage=storage,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex=set();hashes=set();prior=[]
    for p in sorted(a.prior_dir.glob("*/*.json")):
        if p.name not in ("raw.json","inventory.json") or p.parent==a.output_dir:continue
        z=json.loads(p.read_text());assets=z.get("asset_hashes") if isinstance(z,dict) else None
        if assets==m:
            rr=z["inventory"]+z.get("exclusions",[]);rr=[r for r in rr if r.get("split","Train")=="Train"]
        elif isinstance(assets,dict) and assets.get("vision")==m:rr=[r for r in z["inventory"] if r["modality"]=="vision"]
        elif isinstance(assets,dict) and assets.get("nmnist")==m:rr=[r for r in z["rows"] if r["source"]=="nmnist_train"]
        else:continue
        for r in rr:
            ex.add(r.get("name",r.get("index")));hashes.add(r.get("sha256",r.get("recording_sha256")))
        prior.append(str(p))
    if len(prior)<12:raise RuntimeError("incomplete prior inventory")
    runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (2531,2539):
        r=run(a.assets,ex,hashes,seed);ex.update(x["index"] for x in r["inventory"]);rows.extend(r.pop("rows"));runs.append(r);print(seed,r["actual_source_ticks"],flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for arm in ARMS+tuple(f"{m}:{t}" for m in MODES for t in METHODS):
        for kind in KINDS:
            x=[r for r in rows if (r["arm"],r["kind"])==(arm,kind)];known=[r for r in x if r["target"] is not None];novel=[r for r in x if r["target"] is None]
            metrics[f"{arm}:{kind}"]=dict(stored=len(known),novel=len(novel),exact=sum(r["exact"] for r in known),mean_bit=sum(r["bit"] for r in known)/len(known),identity_correct=sum(r["identity"]==r["target"] for r in known),accepted_exact=sum(r["accepted"] and r["exact"] for r in known),accepted_wrong=sum(r["accepted"] and not r["exact"] for r in known),false_exact_novel=sum(r["false_exact_novel"] for r in novel),novel_accepted=sum(r["accepted"] for r in novel),novel_distinct_target=sum(r["novel_distinct_target"] for r in novel),certified=sum(r.get("certified",False) for r in x),mean_certified_bits=sum(r.get("certified_bits",0) for r in x)/len(x),raw_fp32_equal=sum(r.get("raw_fp32_equal",False) for r in x),certified_accepted=sum(r.get("certified",False) and r["accepted"] for r in x))
    s=dict(metrics=metrics,counts={k:sum(r[k] for r in runs) for k in ("actual_source_ticks","actual_native_writes","actual_native_retrievals")},banks=runs[0]["banks"],weight_storage=runs[0]["weight_storage"],release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
