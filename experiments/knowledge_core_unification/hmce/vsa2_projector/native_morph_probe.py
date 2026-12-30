"""Actual Flat input-only source observations, not physical ticks or native memory.

Reuses the openly documented Stage1 authored scenario challenge. Its positive
statements are selected externally; labels enter evaluation only, never
discover(). This is not a fresh natural corpus or semantic independence proof.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import numpy as np

from .native_probe import ASSETS, corpus
from .contextual import STOCK, ROLES, TRANSITIONS, sequence_views
from .experience import Witness, discover
from .semantic_atlas import Catalog, Policy, Refused, _sha

CONTRAST=(
    ("A pale rectangle occupies the center of the sheet.",
     "The ledger contains twelve numbered pages.","The drawer is beside a window.",
     "Three blue circles appear on the card.","The cabinet has brass handles.",
     "The corridor has gray tiles.","A square table stands in the hall.",
     "A label contains six black digits.","The book has a green cover.",
     "The box contains four wooden beads.","A silver frame surrounds the portrait.",
     "The tray rests on a shelf."),
    ("The notebook lies next to a glass bowl.","A lamp sits on a short stand.",
     "The shelf holds two folded towels.","A red stripe crosses the panel.",
     "The cup has a round base.","The folder contains a printed map.",
     "A small rug covers the floor.","The door has two round knobs."),
)


def _normalize(x):
    x=np.asarray(x,dtype=float); n=np.linalg.norm(x)
    if n<=1e-12: raise Refused("zero observation")
    return x/n


def _feature(views,arm):
    if arm=="stock64": return np.asarray(views[STOCK],dtype=float)
    # Fixed equal-width order-sensitive superposition, no label fit.
    return (_normalize(views[STOCK])+np.roll(_normalize(views[ROLES]),17)
            +np.roll(_normalize(views[TRANSITIONS]),39))/np.sqrt(3.)


def _evaluate(data,contrast,arm,seed):
    context="authored-input/v1/"+arm
    sensor="flat-vsa64/"+arm
    c=Catalog("native-morph-"+str(seed)+"-"+arm,Policy(min_fit=8,min_cal=6,min_negative=6))
    def witness(row):
        return Witness(_sha(row.group),row.identity,sensor,context,_feature(row.views,arm))
    fit=[];cal=[];test=[]
    for part,out in ((data["fit"],fit),(data["cal"],cal),(data["test"],test)):
        for row in part:
            label,annotation=next(iter(row.annotations.items()))
            if annotation.occupancy==(0.,0.,1.):
                out.append((label,witness(row)))
    neg=[[Witness(_sha([i,receipt]),receipt,sensor,context,_feature(v,arm))
          for receipt,v in rr] for i,rr in enumerate(contrast)]
    before=c.digest()
    try:
        report=discover(c,context,sensor,[w for _,w in fit],[w for _,w in cal],neg[0])
    except Refused as e:
        report={"born":[],"rejected":[str(e)],"m_before":before,"m_after":c.digest()}
    # Label mapping solely for diagnostics, determined on fit, not held.
    votes={}
    for label,w in fit:
        r=c.route(w.point,context)
        if r.status=="routed":
            ref=r.candidates[0].chart
            v=votes.setdefault(ref,{})
            v[label]=v.get(label,0)+1
    mapping={r:max(v,key=lambda k:(v[k],k)) for r,v in votes.items()}
    counters={"n":len(test),"correct":0,"wrong":0,"unknown":0,"ambiguous":0,"budget":0,
              "unmapped":0,"nearest_centroid_correct":0,"nearest_fit_correct":0}
    labels=sorted({label for label,_ in fit})
    centers=np.stack([np.mean([w.point for label,w in fit if label==name],axis=0) for name in labels])
    fx=np.asarray([w.point for _,w in fit])
    for label,w in test:
        r=c.route(w.point,context)
        if r.status=="routed":
            pred=mapping.get(r.candidates[0].chart)
            counters["unmapped" if pred is None else "correct" if pred==label else "wrong"]+=1
        else:counters[{"unknown":"unknown","ambiguous":"ambiguous","compute_budget_exhausted":"budget"}[r.status]]+=1
        counters["nearest_centroid_correct"]+=labels[np.argmin(np.linalg.norm(centers-w.point,axis=1))]==label
        counters["nearest_fit_correct"]+=fit[int(np.argmin(np.linalg.norm(fx-w.point,axis=1)))][0]==label
    counters["ood_n"]=len(neg[1]);counters["ood_routed"]=sum(c.route(w.point,context).status=="routed" for w in neg[1])
    return {"discovery":report,"held":counters,"fit_label_votes":{str(k.space):v for k,v in votes.items()},
            "scope":"read-only input feature geometry; no HKB/native writer"}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True);p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[8311,8317])
    a=p.parse_args()
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    for f,h in ASSETS.items():
        if sha256((a.assets/"data"/"gpt2"/f).read_bytes()).hexdigest()!=h:
            raise RuntimeError("GPT2 asset SHA mismatch")
    torch.set_num_threads(1)
    output={"scope":"actual disposable Flat input-only, previously authored four-axis challenge; not physical learning",
            "assets":ASSETS,"seeds":{}}
    for seed in a.seeds:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),
                  speech_representation="coincidence",collect_telemetry=False)
        try:
            before=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
            rows,shuffled,_,receipt=corpus(core)
            contrast=[];control=[]
            for texts in CONTRAST:
                cv=[];sv=[]
                for text in texts:
                    ids=core.encode_text(text)
                    stim=core.compute_stimulus_vec64(ids).detach().float().cpu().contiguous().numpy()
                    tokens=np.stack([core.get_vec64(t).detach().float().cpu().contiguous().numpy() for t in ids])
                    identity=sha256(text.encode()).hexdigest()
                    rng=np.random.default_rng(int(identity[:16],16)); order=rng.permutation(len(ids))
                    if np.array_equal(order,np.arange(len(ids))):order=np.roll(order,1)
                    cv.append((identity,sequence_views(stim,tokens)))
                    sv.append((identity,sequence_views(stim,tokens,permutation=order)))
                contrast.append(cv);control.append(sv)
            after=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
            if after!=before:raise RuntimeError("input acquisition changed clock")
        finally:core.close()
        arms={}
        for name,data,neg,feature in (("stock64",rows,contrast,"stock64"),
                 ("ordered64",rows,contrast,"ordered64"),("scrambled64",shuffled,control,"scrambled64")):
            r=_evaluate(data,neg,feature,seed)
            arms[name]=r;print(seed,name,r["held"],r["discovery"]["born"],flush=True)
        output["seeds"][str(seed)]={"arms":arms,"input_receipt":receipt,"clocks_before":before,"clocks_after":after}
    a.out.write_text(json.dumps(output,indent=2,allow_nan=False))

if __name__=="__main__":main()
