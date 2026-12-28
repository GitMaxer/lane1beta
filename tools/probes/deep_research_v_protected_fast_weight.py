#!/usr/bin/env python3
"""V112 protected subspace delta updates on actual native sensory future associations."""
from __future__ import annotations
import argparse,json,sys,zipfile,hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_shd_native_memory import DIM,DualHippocampus,HippocampusCfg,export_runtime_tree,load_runtime_tree,data_sha256
from ziwago.research.nmnist_events import event_bins
from ziwago.research.causal_gain import normalize_stream
from ziwago.research.multimodal_assoc import AssociativeBank,key
from ziwago.research.versioned_assoc_bank import VersionedBank
from ziwago.research.protected_fast_weight import FastWeight
MODES=("binary","multimodal")
METHODS=("nearest","ridge","delta","protected_delta")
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
    versions={m:VersionedBank() for m in MODES};original={}
    for i,(name,target,obs) in enumerate(items[:30]):
        b=obs["base"];original[i]={m:versions[m].write(i,make_key(b[20],m),values[i],source_receipt=data_sha256(dict(name=name,mode=m,source=b[20],target=b[50]))) for m in MODES}
    revisions={};old_values=torch.stack(values);fast={};receipts={}
    for m in MODES:
        x=torch.stack(ktr[m]);fw={t:FastWeight(x.shape[1],old_values.shape[1]) for t in ("delta","protected_delta")};fast[m]=fw
        receipts[m]={t:dict(initial_ok=0,revised_ok=0,refused=0,protected_max_drift=0.) for t in fw}
        for i,k in enumerate(x):
            for t,w in fw.items():
                p=x[:i] if t=="protected_delta" else None
                if w.write(k,old_values[i],p):receipts[m][t]["initial_ok"]+=1
                else:receipts[m][t]["refused"]+=1
    for i in range(10):
        j=(i+11)%30
        if torch.equal(values[i],values[j]):continue
        name,_,obs=items[i];other=items[j][2]["base"];b=obs["base"];new_value=other[50]["bin"].reshape(-1).float()
        for m in MODES:
            before=versions[m].sha256()
            try:versions[m].write(i,make_key(b[20],m),new_value,source_receipt=data_sha256(dict(name=name,mode=m,new_target=other[50])),expected_original="wrong")
            except ValueError:
                if versions[m].sha256()!=before:raise RuntimeError("refused replacement changed record")
            else:raise RuntimeError("unexpected unbound replacement")
            versions[m].write(i,make_key(b[20],m),new_value,source_receipt=data_sha256(dict(name=name,mode=m,new_target=other[50])),expected_original=original[i][m])
        for m in MODES:
            x=torch.stack(ktr[m]);p=x[torch.arange(len(x))!=i]
            for t,w in fast[m].items():
                before_other=w.predict(p)
                if w.write(x[i],new_value,p if t=="protected_delta" else None):receipts[m][t]["revised_ok"]+=1
                else:receipts[m][t]["refused"]+=1
                drift=float((w.predict(p)-before_other).abs().max())
                receipts[m][t]["protected_max_drift"]=max(receipts[m][t]["protected_max_drift"],drift)
        count=recv.n_stored;recv.reset_ca3_sequence();recv.ca3_store_pair(b[20]["raw"],other[50]["raw"])
        if recv.n_stored!=count+1 or recv.w_ca3_seq.count_nonzero():raise RuntimeError("actual revised native pair mismatch")
        revisions[i]=j
    if not revisions:raise RuntimeError("missing distinct actual target revision")
    load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
    if data_sha256(export_runtime_tree(owner))!=base:raise RuntimeError("source rollback failure")
    y=torch.stack([versions["multimodal"].records[i]["value"] for i in range(30)]);banks={m:versions[m].fit() for m in MODES};native_receipts=0
    before=data_sha256((recv.w_ca3,recv.w_ca3_assoc,recv.w_ca3_seq))
    for name,target,obs in items:
        old_expected=(obs["base"][50]["bin"].reshape(-1)>0);expected=(y[target]>0) if target is not None else old_expected
        distinct=not bool((y>0).eq(expected).all(-1).any())
        for kind,view in obs.items():
            if 20 not in view:continue
            k=view[20];native=recv.ca3_retrieve(k["bin"].reshape(1,-1)).bool()[0];native_receipts+=1
            def metrics(pred,identity=None,accept=True):
                return dict(exact=bool(torch.equal(pred,expected)),bit=float((pred==expected).float().mean()),target=target,identity=identity,accepted=accept,revised=target in revisions,old_exact=bool(torch.equal(pred,old_expected)),
                    false_exact_novel=bool(target is None and distinct and ((y>0)==pred).all(-1).any()),novel_distinct_target=bool(target is None and distinct))
            rows.append(dict(seed=seed,index=name,kind=kind,arm="native_ca3",**metrics(native)))
            for m,bank in banks.items():
                try:q=make_key(k,m)
                except ValueError:continue
                for meth in METHODS:
                    r=bank.predict(q,meth if meth in ("nearest","ridge") else "ridge")
                    if meth in fast[m]:r["pred"]=fast[m][meth].predict(q)>0
                    rows.append(dict(seed=seed,index=name,kind=kind,arm=f"{m}:{meth}",similarity=r["similarity"],margin=r["margin"],**metrics(r["pred"],r["identity"],r["accepted"])))
    if data_sha256((recv.w_ca3,recv.w_ca3_assoc,recv.w_ca3_seq))!=before:raise RuntimeError("native recall changed trained state")
    return dict(seed=seed,inventory=inventory,actual_source_ticks=ticks,actual_native_writes=recv.n_stored,actual_native_retrievals=native_receipts,banks={m:b.report() for m,b in banks.items()},revisions=revisions,fast_weight_receipts=receipts,rows=rows)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--classifier",type=Path,required=True);q.add_argument("--prior",type=Path,action="append",required=True);q.add_argument("--prior-cross",type=Path,action="append",required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);pc=json.loads(a.classifier.read_text())
    if pc["asset_hashes"]!=m:raise ValueError("archive mismatch")
    ex={r["name"] for r in pc["inventory"]+pc["exclusions"] if r["split"]=="Train"};hashes={r["sha256"] for r in pc["inventory"]+pc["exclusions"]}
    for p in a.prior:
        z=json.loads(p.read_text())
        if z["asset_hashes"]!=m:raise ValueError("archive mismatch")
        ex.update(x["index"] for x in z["inventory"]);hashes.update(x.get("recording_sha256",x.get("sha256")) for x in z["inventory"])
    for p in a.prior_cross:
        z=json.loads(p.read_text())
        if z["asset_hashes"]["vision"]!=m:raise ValueError("archive mismatch")
        ex.update(x["index"] for x in z["inventory"] if x["modality"]=="vision");hashes.update(x["sha256"] for x in z["inventory"] if x["modality"]=="vision")
    runs=[];rows=[];out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    for seed in (2203,2207):
        r=run(a.assets,ex,hashes,seed);ex.update(x["index"] for x in r["inventory"]);rows.extend(r.pop("rows"));runs.append(r);print(seed,r["actual_source_ticks"],flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,runs=runs,inventory=[x for r in runs for x in r["inventory"]],release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (out/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    metrics={}
    for arm in ("native_ca3",)+tuple(f"{m}:{t}" for m in MODES for t in METHODS):
        for kind in KINDS:
            x=[r for r in rows if (r["arm"],r["kind"])==(arm,kind)];known=[r for r in x if r["target"] is not None];novel=[r for r in x if r["target"] is None]
            rev=[r for r in known if r["revised"]];protected=[r for r in known if not r["revised"]]
            metrics[f"{arm}:{kind}"]=dict(revised=len(rev),revised_exact=sum(r["exact"] for r in rev),revised_old_exact=sum(r["old_exact"] for r in rev),protected=len(protected),protected_exact=sum(r["exact"] for r in protected),stored=len(known),novel=len(novel),exact=sum(r["exact"] for r in known),mean_bit=sum(r["bit"] for r in known)/len(known),identity_correct=sum(r["identity"]==r["target"] for r in known),accepted_exact=sum(r["accepted"] and r["exact"] for r in known),accepted_wrong=sum(r["accepted"] and not r["exact"] for r in known),false_exact_novel=sum(r["false_exact_novel"] for r in novel),novel_accepted=sum(r["accepted"] for r in novel),novel_distinct_target=sum(r["novel_distinct_target"] for r in novel))
    s=dict(metrics=metrics,counts={k:sum(r[k] for r in runs) for k in ("actual_source_ticks","actual_native_writes","actual_native_retrievals")},banks=runs[0]["banks"],release_permitted=False)
    (out/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
