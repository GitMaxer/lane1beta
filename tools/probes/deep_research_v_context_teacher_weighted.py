#!/usr/bin/env python3
"""Actual native teacher first/EOS competition, matched source-weighted full W."""
from __future__ import annotations
import argparse,json,sys,tempfile
from pathlib import Path
from contextlib import contextmanager
from functools import wraps
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_context_address_scan import FAMILIES,VALUES,SEEDS,source,paraphrase
from ziwago.research.native_continual import SequenceCase,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.research.weighted_native_projector import fit_weighted
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256

@contextmanager
def observe(core,rows):
    name="_language_token_distribution";native=getattr(core,name);had=name in vars(core);prior=vars(core).get(name)
    @wraps(native)
    def watch(q,prefix,pos,*args,**kw):
        result=native(q,prefix,pos,*args,**kw);ids,logits,out,l5=result
        rows.append(dict(pos=pos,prefix=tuple(prefix),logits=logits.detach().cpu().clone(),ids=tuple(ids),event=core.spiking_language_loop.last_spike_nonzero))
        return result
    setattr(core,name,watch)
    try:yield
    finally:
        if had:setattr(core,name,prior)
        else:delattr(core,name)

def score_rows(x,y,vocab,w,eos,positions):
    scores=x.to(w)@w;ids=torch.tensor(vocab);labels=torch.tensor([vocab.index(t) for t in y.tolist()]);ec=vocab.index(eos)
    result=[]
    for i,sc in enumerate(scores):
        t=int(labels[i]);best=int(sc.argmax());mask=sc.clone();mask[t]=-torch.inf
        result.append(dict(position=positions[i],target=int(y[i]),winner=int(ids[best]),target_margin=float(sc[t]-mask.max()),target_rank=1+int((sc>sc[t]).sum()),eos=float(sc[ec]),correct=best==t))
    return result

@torch.no_grad()
def run(path,f,mode):
    from tokenizers import Tokenizer
    oracle=Tokenizer.from_file(str(path/"tokenizer.json"));seed=SEEDS[f];context,objects=FAMILIES[f]
    with tempfile.TemporaryDirectory(prefix="lane-context-teacher-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            core.episodic_token_evidence_enabled=True
            def encode(p):
                ids=core.encode_text(p)
                if ids!=oracle.encode(" "+p,add_special_tokens=False).ids:raise RuntimeError("BPE mismatch")
                return ids
            facts=list(zip(objects,VALUES));pairs=[];cases=[]
            for j,(o,v) in enumerate(facts):
                p=source(context,o);q=encode(p);y=encode(v)
                if len(y)!=1 or y[0] in q:raise RuntimeError("target in query")
                pairs.append(TokenizedDialogPair("native-context-address",q,y));cases.append(SequenceCase(f"{seed}:train:{j}",f"{seed}:train:{j}",p,"old_train",tuple(y)+(core.eos_token_id,)))
            start=core.chemistry.tick;stats=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=["spiking","hippocampus"]);train_ticks=core.chemistry.tick-start
            core.life.hippo.theta.configure("token",3.)
            loop=core.spiking_language_loop;vocab=tuple(loop.token_ids);w0=loop.w_projector.detach().clone();caps=[];receipts=[];positions=[]
            for c in cases:
                obs=[]
                with observe(core,obs):a,r=capture_teacher_positions(core,c)
                teacher=obs[1:];caps.append(a);positions.extend(r["positions"])
                if len(teacher)!=2 or len(a.features)!=2:raise RuntimeError("missing teacher first/EOS native event")
                rec=[]
                for pos,row in enumerate(teacher):
                    sc=row["logits"];idx=row["ids"].index(c.target_ids[pos]);win=int(sc.argmax());eo=row["ids"].index(core.eos_token_id);other=sc.clone();other[idx]=-torch.inf
                    rec.append(dict(position=pos,target=c.target_ids[pos],winner=row["ids"][win],target_rank=1+int((sc>sc[idx]).sum()),target_margin=float(sc[idx]-other.max()),eos=float(sc[eo]),event=row["event"],logit_sha=data_sha256(sc)))
                calc=score_rows(a.features,a.targets,vocab,w0,core.eos_token_id,r["positions"])
                if [x["winner"] for x in calc]!=[x["winner"] for x in rec]:raise RuntimeError("native teacher decoder score mismatch")
                receipts.append(dict(case_id=c.case_id,teacher=rec,receipt=r,feature_cosine=float(torch.nn.functional.cosine_similarity(a.features[0],a.features[1],dim=0)),feature_norms=a.features.norm(dim=1).tolist()))
            x=torch.cat([a.features for a in caps]);y=torch.cat([a.targets for a in caps]);eos=core.eos_token_id
            weights=torch.where(y==eos,1./len(facts),1.).double()
            arms={"stock":w0}
            if mode=="fit":
                arms.update(unweighted=fit_weighted(x,y,vocab,ridge=.01),balanced=fit_weighted(x,y,vocab,ridge=.01,weights=weights),residual_balanced=fit_weighted(x,y,vocab,ridge=.01,weights=weights,anchor=w0))
            teacher={name:score_rows(x,y,vocab,w,eos,positions) for name,w in arms.items()}
            tests=[]
            # Fixed first 4 stored facts selected without considering native outcomes;
            # exact source is diagnostic, paraphrase unseen surface, unknown not scored
            # as semantic correct, all existing native vocabulary stays available.
            if mode=="fit":
                for j,(o,v) in enumerate(facts[:4]):
                    expected=tuple(encode(v))+(eos,)
                    for kind,p in (("exact",source(context,o)),("paraphrase",paraphrase(context,o)),("wrong_context",source("airport",o))):
                        tests.append(SequenceCase(f"{seed}:{j}:{kind}",f"{seed}:{j}:{kind}",p,"old_holdout",expected))
            results={}
            for name,w in arms.items():
                if mode=="fit":
                    loop.w_projector.copy_(w);results[name]=score_closed_loop(core,tuple(tests),max_tokens=3)
                    print(seed,name,results[name]["exact"],flush=True)
            loop.w_projector.copy_(w0)
            return dict(seed=seed,family=context,vocab=len(vocab),width=loop.d_features,stock_weight_sha=data_sha256(w0),stock_weight_bytes=w0.numel()*w0.element_size(),training_ticks=train_ticks,training_updates=stats["spiking_token_updates"],teacher_receipts=receipts,teacher=teacher,results=results,teacher_physical_ticks=sum(r["receipt"]["cost"]["physical_acquisition_ticks"] for r in receipts))
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--family",type=int,required=True);q.add_argument("--mode",choices=("diagnostic","fit"),default="fit");a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    r=run(a.assets,a.family,a.mode);(d/f"family_{a.family}.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    teachers={}
    for name,v in r["teacher"].items():
        teachers[name]={str(p):dict(n=sum(x["position"]==p for x in v),correct=sum(x["position"]==p and x["correct"] for x in v),mean_margin=sum(x["target_margin"] for x in v if x["position"]==p)/sum(x["position"]==p for x in v)) for p in (0,1)}
    groups={}
    for arm,rep in r["results"].items():
        for kind in ("exact","paraphrase","wrong_context"):
            v=[x for x in rep["rows"] if x["case_id"].endswith(":"+kind)]
            groups[f"{arm}:{kind}"]=dict(n=len(v),exact=sum(x["completed_exact"] for x in v) if kind!="wrong_context" else None,first=sum(x["first_correct"] for x in v) if kind!="wrong_context" else None,immediate_eos=sum(x["immediate_eos"] for x in v),learned_eos=sum(x["learned_eos"] for x in v),ticks=sum(x["physical_ticks"] for x in v))
    s=dict(family=r["family"],vocab=r["vocab"],width=r["width"],training_ticks=r["training_ticks"],training_updates=r["training_updates"],teacher_physical_ticks=r["teacher_physical_ticks"],teacher=teachers,groups=groups,release_permitted=False);(d/f"summary_{a.family}.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
