#!/usr/bin/env python3
"""Actual native event features: fixed-budget retained score constraints."""
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes import deep_research_v_latent_stats_revision as vis
from tools.probes import deep_research_v_shd_latent_stats_revision as aud
from tools.probes.deep_research_v_temporal_class_exit import acquire,features
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.weighted_teacher_ledger import FoldedWeightedProjector
from ziwago.research.anchored_folded_revision import anchored_revision,soft_anchored_revision
from ziwago.research.interference_anchor_selection import select_anchors,select_by_priority,folded_source_loss_increase
@torch.no_grad()
def run(path,prior,seed,acoustic,fresh=False,soft=False,interference=False,loss_priority=False):
    g=torch.Generator().manual_seed(seed);dim=(aud if acoustic else vis).DIM;e=torch.eye(dim);w=torch.cat((e,(e+e[torch.randperm(dim,generator=g)])*.5));data={};ticks=0;spikes=0;receipt_rows=[]
    if acoustic:
        import h5py
        files=(("train",h5py.File(path/"shd_train.h5","r")),("test",h5py.File(path/"shd_test.h5","r")))
    else:files=(("Train",zipfile.ZipFile(path/"Train.zip")),("Test",zipfile.ZipFile(path/"Test.zip")))
    for split,f in files:
        rr=[]
        with f:
            for r in prior["inventory"]:
                if r["split"]!=split or r.get("role")=="excluded_cropped":continue
                idx=r["index"]
                if acoustic:
                    x,total,cropped=aud.event_bins(f["spikes/times"][idx],f["spikes/units"][idx])
                    if cropped or data_sha256(x)!=r["input_sha256"]:raise RuntimeError("actual source drift")
                else:
                    raw=f.read(idx);x,rc=vis.event_bins(raw)
                    if hashlib.sha256(raw).hexdigest()!=r["sha256"] or rc["cropped"]:raise RuntimeError("actual source drift")
                s,_=acquire(x,seed,w);ticks+=len(s);spikes+=int(s.sum())
                raster=data_sha256(s)
                if not fresh and raster!=r["native_raster_sha256"]:raise RuntimeError("actual raster drift")
                receipt_rows.append(dict(index=idx,split=split,label=r["label"],input_sha256=data_sha256(x),native_raster_sha256=raster,actual_ticks=len(s)))
                rr.append((idx,r["label"],torch.cat((features(s),torch.ones(1))).double()))
        data[split.lower()]=rr
    tr=data["train"];te=data["test"];labels=torch.tensor([r[1] for r in tr]);tl=torch.tensor([r[1] for r in te]);c=20 if acoustic else 10
    x=torch.stack([r[2] for r in tr]);tx=torch.stack([r[2] for r in te]);y=torch.nn.functional.one_hot(labels,c).double()-1/c
    old=(labels<c//2).nonzero().flatten();new=(labels>=c//2).nonzero().flatten()
    def exact(ix):
        q=x[ix];g=q@q.T;g.diagonal().add_(.01);return q.T@torch.linalg.solve(g,y[ix])
    w0=exact(old).float();ref=FoldedWeightedProjector(tuple(range(c)),torch.arange(c),w0,torch.zeros(x.shape[1]),data_sha256((x[old],labels[old])))
    q=x[new];gram=q@q.T;gram.diagonal().add_(.01);append=(w0.double()+q.T@torch.linalg.solve(gram,y[new]-q@w0.double())).float()
    joint=exact(torch.cat((old,new))).float();rows=[]
    def record(name,w,anchors=None,report=None):
        p=tx@w.double();base=tx@w0.double();ret=(x[old]@(w.double()-w0.double()))
        rows.append(dict(mode=name,anchor_count=0 if anchors is None else len(anchors),anchor_ids=[] if anchors is None else [tr[int(i)][0] for i in anchors],anchor_report=report,old_source_max_score_drift=float(ret.abs().max()),old_source_rms_score_drift=float(ret.square().mean().sqrt()),old_test_agreement=int(((p.argmax(1)==base.argmax(1))&(tl<c//2)).sum()),groups={name:dict(n=int(mask.sum()),correct=int(((p.argmax(1)==tl)&mask).sum())) for name,mask in (("old",tl<c//2),("new",tl>=c//2))}))
    record("old_only",w0);record("append_unconstrained",append);record("joint_refit",joint)
    for budget in (1,2,4,0):
        ids=old if budget==0 else torch.cat([(labels==i).nonzero().flatten()[:budget] for i in range(c//2)])
        out,report=anchored_revision(ref,x[ids],x[ids],x[new],labels[new],ridge=.01)
        record("anchor_all" if budget==0 else f"anchor_{budget}_per_class",out.materialize(),ids,report)
    # Equal fixed budget, source-only pivoted residual norm per class. Not
    # calibrated against reserve accuracy; deterministic ties by source order.
    selected=[];basis=[]
    for turn in range(2):
        for label in range(c//2):
            candidates=[int(i) for i in (labels==label).nonzero().flatten() if int(i) not in selected]
            if not candidates:continue
            opts=[]
            for i in candidates:
                q=x[i].clone()
                for b in basis:q-=torch.dot(q,b)*b
                opts.append((float(q.norm()),i,q))
            _,i,q=max(opts,key=lambda z:(z[0],-z[1]));selected.append(i)
            if q.norm()>1e-10:basis.append(q/q.norm())
    ids=torch.tensor(selected);out,report=anchored_revision(ref,x[ids],x[ids],x[new],labels[new],ridge=.01)
    record("anchor_rank_2_per_class",out.materialize(),ids,report)
    if interference:
        change=append.double()-w0.double()
        for rank_aware in (False,True):
            ids=old[select_anchors(x[old],labels[old],change,per_label=2,rank_aware=rank_aware)]
            out,report=anchored_revision(ref,x[ids],x[ids],x[new],labels[new],ridge=.01)
            record("anchor_interference_rank2" if rank_aware else "anchor_interference2",out.materialize(),ids,report)
    if loss_priority:
        provisional=FoldedWeightedProjector(ref.vocab,ref.support,append,ref.common,data_sha256((ref.source_sha256,append)))
        priority=torch.tensor(folded_source_loss_increase(ref,provisional,[(x[i:i+1],labels[i:i+1],torch.ones(1,dtype=torch.float64)) for i in old.tolist()]),dtype=torch.float64)
        direct=((x[old]@append.double()-y[old]).square()-(x[old]@w0.double()-y[old]).square()).sum(1)
        if not torch.allclose(priority,direct,rtol=1e-8,atol=1e-10):raise RuntimeError("actual source folded loss parity")
        for rank_aware in (False,True):
            ids=old[select_by_priority(x[old],labels[old],priority.clamp_min(0),per_label=2,rank_aware=rank_aware)]
            out,report=anchored_revision(ref,x[ids],x[ids],x[new],labels[new],ridge=.01)
            report.update(original_source_loss_increase=priority.tolist(),negative_priority_count=int((priority<0).sum()))
            record("anchor_loss_rank2" if rank_aware else "anchor_loss2",out.materialize(),ids,report)
    if soft:
        for mu in (.1,1.,10.):
            out,report=soft_anchored_revision(ref,x[old],x[old],x[new],labels[new],retention_weight=mu)
            record(f"soft_all_{mu:g}",out.materialize(),old,report)
        out,report=soft_anchored_revision(ref,x[old],x[old],x[new],labels[new],retention_weight=1.,energy_balance=True)
        record("soft_all_energy_balance",out.materialize(),old,report)
    return dict(seed=seed,actual_native_ticks=ticks,actual_native_spikes=spikes,old_train=len(old),new_train=len(new),records=rows,actual_source_receipts=receipt_rows,fresh_source=fresh,soft_source_penalty=soft,release_permitted=False)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--acoustic",action="store_true");q.add_argument("--fresh",action="store_true");q.add_argument("--soft",action="store_true");q.add_argument("--interference",action="store_true");q.add_argument("--loss-priority",action="store_true");a=q.parse_args();torch.set_num_threads(1)
    prior=json.loads(a.matched_inventory.read_text());m=(aud if a.acoustic else vis).manifest(a.assets)
    if m!=prior["asset_hashes"]:raise RuntimeError("asset drift")
    runs=[]
    for r in ([dict(seed=5107 if a.acoustic else 5101,inventory=prior["inventory"])] if a.fresh else prior["runs"]):
        out=run(a.assets,r,r["seed"],a.acoustic,a.fresh,a.soft,a.interference,a.loss_priority);runs.append(out);print(out["seed"],[(v["mode"],v["groups"]) for v in out["records"]],flush=True)
    a.output_dir.mkdir(parents=True,exist_ok=True);(a.output_dir/"summary.json").write_text(json.dumps(dict(asset_hashes=m,matched_inventory=str(a.matched_inventory),runs=runs,release_permitted=False),indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
