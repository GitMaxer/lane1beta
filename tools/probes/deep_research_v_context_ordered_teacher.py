#!/usr/bin/env python3
"""Actual native ordered-residual context collision teacher fit, matched source/control/reserve."""
from __future__ import annotations
import argparse,json,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_context_pair_binding import FAMILIES,VALUES,source,para
from ziwago.research.native_continual import SequenceCase,score_closed_loop
from ziwago.research.on_policy_rehearsal import observe_features
from ziwago.research.active_coverage import capture_with_cost
from ziwago.research.weighted_native_projector import fit_weighted
from ziwago.research.native_pair_dual_projector import fit_pair_dual
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(path,f):
    from tokenizers import Tokenizer
    oracle=Tokenizer.from_file(str(path/"tokenizer.json"));seed=(4349,4357)[f];contexts,objects=FAMILIES[f]
    facts=[(contexts[i],objects[j],VALUES[2*i+k]) for i in range(3) for k,j in enumerate((i,(i+1)%3))]
    with tempfile.TemporaryDirectory(prefix="lane-pair-teacher-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            core.episodic_token_evidence_enabled=True
            def encode(p):
                ids=core.encode_text(p)
                if ids!=oracle.encode(" "+p,add_special_tokens=False).ids:raise RuntimeError("BPE mismatch")
                return ids
            pairs=[];cases=[]
            for j,(c,o,v) in enumerate(facts):
                p=source(c,o);q=encode(p);y=encode(v)
                if len(y)!=1 or y[0] in q:raise RuntimeError("target in query")
                pairs.append(TokenizedDialogPair("native-pair-context",q,y));cases.append(SequenceCase(f"{seed}:train:{j}",f"{seed}:train:{j}",p,"old_train",tuple(y)+(core.eos_token_id,)))
            start=core.chemistry.tick;stats=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=["spiking","hippocampus"]);train_ticks=core.chemistry.tick-start
            core.life.hippo.theta.configure("token",3.);loop=core.spiking_language_loop;vocab=tuple(loop.token_ids);w0=loop.w_projector.detach().clone()
            fits={};receipts={}
            for mode in ("native","consistent","angle_control"):
                caps=[];rec=[];first_indices={};positions=[];cursor=0
                for c in cases:
                    observed=[]
                    with observe_features(core) as observed:a,cost=capture_with_cost(core,c,query_preparation_mode=mode)
                    pos=[i for i,v in enumerate(observed[1:]) if v["eventful"]]
                    if len(pos)!=len(a.features):raise RuntimeError("actual teacher feature position mismatch")
                    rec.append(dict(cost=cost,positions=pos));caps.append(a)
                    for j,p in enumerate(pos):
                        if p==0:first_indices[len(caps)-1]=cursor+j
                        positions.append(p)
                    cursor+=len(a.features)
                x=torch.cat([v.features for v in caps]);y=torch.cat([v.targets for v in caps]);w=fit_weighted(x,y,vocab,ridge=.01)
                cols=torch.tensor([vocab.index(t) for t in y.tolist()]);sc=x@w;pos=torch.tensor(positions)
                expected_pairs=tuple((i,j) for i,(c,o,v) in enumerate(facts) for j,(cc,oo,vv) in enumerate(facts) if i<j and (c==cc or o==oo))
                norms=[float((x[first_indices[i]]-x[first_indices[j]]).norm()) for i,j in expected_pairs if i in first_indices and j in first_indices]
                receipts[mode]=dict(teacher_ticks=sum(r["cost"]["physical_acquisition_ticks"] for r in rec),teacher=dict(first_n=int((pos==0).sum()),first_correct=int(((sc.argmax(1)==cols)&(pos==0)).sum()),eos_n=int((pos==1).sum()),eos_correct=int(((sc.argmax(1)==cols)&(pos==1)).sum())),pair_norms=norms,exact_collisions=sum(v<=1e-12 for v in norms),missing_pairs=len(expected_pairs)-len(norms),records=rec)
                # Retain exact observed inputs, not three expanded 103MB Ws.
                fits[mode]=(x,y)
                print(seed,mode,"teacher",receipts[mode]["teacher"],flush=True)
            tests=[]
            for j,(c,o,v) in enumerate(facts):
                expected=tuple(encode(v))+(core.eos_token_id,)
                for kind,p in (("exact",source(c,o)),("paraphrase",para(c,o))):tests.append(SequenceCase(f"{seed}:{j}:{kind}",f"{seed}:{j}:{kind}",p,"old_holdout",expected))
            for j,c in enumerate(contexts):
                missing=next(z for z in objects if not any(a==c and b==z for a,b,_ in facts))
                expected=tuple(encode(VALUES[j]))+(core.eos_token_id,)
                tests.append(SequenceCase(f"{seed}:{j}:missing_pair",f"{seed}:{j}:missing_pair",source(c,missing),"old_holdout",expected))
            for j,o in enumerate(objects):
                expected=tuple(encode(VALUES[j]))+(core.eos_token_id,)
                tests.append(SequenceCase(f"{seed}:{j}:object_only",f"{seed}:{j}:object_only",f"What is the code for the {o}?","old_holdout",expected))
            results={}
            for mode,(x,y) in fits.items():
                w=fit_weighted(x,y,vocab,ridge=.01);loop.w_projector.copy_(w)
                results[mode]=score_closed_loop(core,tuple(tests),max_tokens=3,query_preparation_mode=mode);print(seed,mode,results[mode]["exact"],flush=True)
                loop.w_projector.copy_(w0)
            return dict(seed=seed,vocab=len(vocab),training_ticks=train_ticks,training_updates=stats["spiking_token_updates"],teacher_receipts=receipts,results=results)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--family",type=int,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    r=run(a.assets,a.family);(d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    groups={}
    for arm,rep in r["results"].items():
        for kind in ("exact","paraphrase","missing_pair","object_only"):
            v=[x for x in rep["rows"] if x["case_id"].endswith(":"+kind)];known=kind in ("exact","paraphrase")
            groups[f"{arm}:{kind}"]=dict(n=len(v),exact=sum(x["completed_exact"] for x in v) if known else None,first=sum(x["first_correct"] for x in v) if known else None,immediate_eos=sum(x["immediate_eos"] for x in v),learned_eos=sum(x["learned_eos"] for x in v),ticks=sum(x["physical_ticks"] for x in v))
    s=dict(**{k:v for k,v in r.items() if k!="results"},groups=groups,release_permitted=False);(d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
