#!/usr/bin/env python3
"""Actual native negative teaching via observed first-position features.

Unknown query targets are explicit training EOS labels after independent real
first native forward. No hard EOS rule or decoder filtering at evaluation.
"""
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
from ziwago.research.on_policy_rehearsal import capture_teacher_positions,observe_features
from ziwago.research.weighted_native_projector import fit_weighted
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256

@torch.no_grad()
def negative_capture(core,p,key):
    before=data_sha256(core.export_runtime_state())
    with observe_features(core) as observed:
        r=run_native_generation_probe(core,[GenerationCase(key,key,p,("__unknown_training__",))],max_tokens=1)
    if len(observed)!=1 or not observed[0]["eventful"] or not r["observed_rollout_receipts_verified"] or data_sha256(core.export_runtime_state())!=before:raise RuntimeError("actual negative feature receipt missing")
    v=observed[0]
    return v["feature"],dict(prompt=p,ticks=r["physical_ticks"],observed_winner=v["winner"],feature_sha=data_sha256(v["feature"]))
def metrics(rep):
    out={}
    for kind in ("exact","paraphrase","wrong_context","unknown_object","object_only"):
        v=[x for x in rep["rows"] if x["case_id"].endswith(":"+kind)]
        if not v:continue
        known=kind in ("exact","paraphrase")
        out[kind]=dict(n=len(v),exact=sum(x["completed_exact"] for x in v) if known else None,first=sum(x["first_correct"] for x in v) if known else None,immediate_eos=sum(x["immediate_eos"] for x in v),learned_eos=sum(x["learned_eos"] for x in v),ticks=sum(x["physical_ticks"] for x in v))
    return out
@torch.no_grad()
def run(path,f,frozen=None):
    from tokenizers import Tokenizer
    oracle=Tokenizer.from_file(str(path/"tokenizer.json"));seed=SEEDS[f];context,objects=FAMILIES[f]
    with tempfile.TemporaryDirectory(prefix="lane-context-negative-") as directory:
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
            core.life.hippo.theta.configure("token",3.);loop=core.spiking_language_loop;vocab=tuple(loop.token_ids);w0=loop.w_projector.detach().clone();caps=[];receipts=[]
            for c in cases:
                cap,r=capture_teacher_positions(core,c);caps.append(cap);receipts.append(r)
            x=torch.cat([v.features for v in caps]);y=torch.cat([v.targets for v in caps]);eos=core.eos_token_id
            neg=[];neg_receipts=[]
            for j,(o,v) in enumerate(facts):
                prompts=[source("clinic" if j%2==0 else "warehouse",o)]
                if j<4:prompts+=[source(context,("helmet","wallet","glove","radio")[j]),f"Tell me the code for the {o}."]
                for p in prompts:
                    encode(p);z,r=negative_capture(core,p,f"{seed}:negative:{len(neg)}");neg.append(z);neg_receipts.append(r)
            nx=torch.stack(neg);ny=torch.full((len(nx),),eos,dtype=torch.long)
            def fit(weight):
                if not weight:return fit_weighted(x,y,vocab,ridge=.01)
                xx=torch.cat((x,nx));yy=torch.cat((y,ny));ww=torch.cat((torch.ones(len(y),dtype=torch.float64),torch.full((len(ny),),weight,dtype=torch.float64)))
                return fit_weighted(xx,yy,vocab,ridge=.01,weights=ww)
            tests=[];count=2 if frozen is None else 4
            for j,(o,v) in enumerate(facts[:count]):
                expected=tuple(encode(v))+(eos,)
                # Different surface and context from negative teaching; no
                # evaluation label enters the forward path.
                options=[("paraphrase",paraphrase(context,o)),("wrong_context",source("airport",o)),("unknown_object",source(context,("spoon","pencil","vase","towel")[j])),("object_only",f"What is the assigned code for the {o}?")]
                if frozen is not None:options.insert(0,("exact",source(context,o)))
                for kind,p in options:tests.append(SequenceCase(f"{seed}:{j}:{kind}",f"{seed}:{j}:{kind}",p,"old_holdout",expected))
            results={};choices=(0.,.25,1.,4.) if frozen is None else tuple(sorted(set((0.,float(frozen)))))
            for weight in choices:
                loop.w_projector.copy_(fit(weight));rep=score_closed_loop(core,tuple(tests),max_tokens=3);results[str(weight)]=rep;print(seed,weight,metrics(rep),flush=True)
            loop.w_projector.copy_(w0)
            return dict(seed=seed,family=context,vocab=len(vocab),training_ticks=train_ticks,training_updates=stats["spiking_token_updates"],teacher_ticks=sum(r["cost"]["physical_acquisition_ticks"] for r in receipts),negative_ticks=sum(r["ticks"] for r in neg_receipts),negative_receipts=neg_receipts,results=results)
        finally:core.close()
def select(r):
    grid=[]
    for weight,rep in r["results"].items():
        m=metrics(rep);known=sum(v["exact"] for k,v in m.items() if k in ("exact","paraphrase"));novel=sum(v["immediate_eos"] for k,v in m.items() if k not in ("exact","paraphrase"));grid.append((float(weight),known,novel))
    # Prefer retained known paraphrase and then unknown immediate EOS.
    return max(grid,key=lambda x:(x[1]+x[2],x[1],x[2],-x[0]))[0],grid
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    source_run=run(a.assets,0);(d/"calibration.json").write_text(json.dumps(source_run,indent=2,allow_nan=False)+"\n")
    weight,grid=select(source_run);(d/"policy.json").write_text(json.dumps(dict(weight=weight,grid=grid),indent=2)+"\n");print("frozen",weight,flush=True)
    reserve=run(a.assets,2,weight);(d/"reserve.json").write_text(json.dumps(reserve,indent=2,allow_nan=False)+"\n")
    s=dict(frozen_weight=weight,calibration={k:metrics(v) for k,v in source_run["results"].items()},reserve={k:metrics(v) for k,v in reserve["results"].items()},actual_training_ticks=source_run["training_ticks"]+reserve["training_ticks"],actual_teacher_ticks=source_run["teacher_ticks"]+reserve["teacher_ticks"],actual_negative_ticks=source_run["negative_ticks"]+reserve["negative_ticks"],release_permitted=False);(d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
