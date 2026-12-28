#!/usr/bin/env python3
"""Actual native paraphrase augmentation with fixed physical recovery and negatives."""
from __future__ import annotations
import argparse,json,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_context_pair_binding import FAMILIES,VALUES,source,para
from tools.probes.deep_research_v_context_eos_physical_recovery import pacing,actual_recovery_free
from ziwago.research.native_continual import SequenceCase
from ziwago.research.active_coverage import capture_with_cost
from ziwago.research.on_policy_rehearsal import observe_features
from ziwago.research.weighted_native_projector import fit_weighted
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(path,f):
    seed=(4349,4357)[f];contexts,objects=FAMILIES[f];facts=[(contexts[i],objects[j],VALUES[2*i+k]) for i in range(3) for k,j in enumerate((i,(i+1)%3))]
    mode="native";extra=1;negative_weight=1.
    with tempfile.TemporaryDirectory(prefix="lane-context-negative-recovery-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            core.episodic_token_evidence_enabled=True;pairs=[];cases=[]
            for j,(c,o,v) in enumerate(facts):
                p=source(c,o);q=core.encode_text(p);y=core.encode_text(v)
                pairs.append(TokenizedDialogPair("native-pair-context",q,y));cases.append(SequenceCase(f"{seed}:train:{j}",f"{seed}:train:{j}",p,"old_train",tuple(y)+(core.eos_token_id,)))
            t=core.chemistry.tick;stat=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=["spiking","hippocampus"]);train_ticks=core.chemistry.tick-t
            core.life.hippo.theta.configure("token",3.);loop=core.spiking_language_loop;vocab=tuple(loop.token_ids);stock=loop.w_projector.detach().clone();caps=[];rec=[]
            for c in cases:
                obs=[]
                with pacing(core,extra,obs):a,r=capture_with_cost(core,c,query_preparation_mode=mode)
                caps.append(a);rec.append(dict(cost=r,teacher=obs[1:]))
            x=torch.cat([v.features for v in caps]);y=torch.cat([v.targets for v in caps]);eos=core.eos_token_id
            aug=[];aug_rec=[]
            for j,(c,o,v) in enumerate(facts):
                p=f"In the {c}, which code belongs to the {o}?"
                case=SequenceCase(f"{seed}:augment:{j}",f"{seed}:augment:{j}",p,"old_train",tuple(core.encode_text(v))+(eos,))
                if set(core.encode_text(v))&set(core.encode_text(p)):raise RuntimeError("answer leak")
                obs=[]
                with pacing(core,extra,obs):a,r=capture_with_cost(core,case,query_preparation_mode=mode)
                aug.append(a);aug_rec.append(dict(prompt=p,cost=r,teacher=obs[1:]))
            ax=torch.cat([v.features for v in aug]);ay=torch.cat([v.targets for v in aug])
            # Explicit novel source labels are attached only AFTER actual first
            # physical native observation; missing pairs selected without any
            # actual decoder outcome. Hold out two genuine missing pairs.
            negatives=[source("clinic",o) for o in objects]+[source(contexts[0],"helmet"),source(contexts[1],"wallet"),source(contexts[2],"glove")]
            negatives += [f"Tell me the code for the {o}." for o in objects]
            missing0=next(o for o in objects if not any(c==contexts[0] and oo==o for c,oo,v in facts))
            negatives.append(source(contexts[0],missing0))
            nx=[];nr=[]
            for j,p in enumerate(negatives):
                case=SequenceCase(f"{seed}:negative:{j}",f"{seed}:negative:{j}",p,"old_train",tuple(core.encode_text("red"))+(eos,))
                # Placeholder reference only used by diagnostic scorer after
                # native forward; no target enters query/selection.
                with observe_features(core) as observed:r,_=actual_recovery_free(core,(case,),extra,mode=mode,max_tokens=1)
                if len(observed)!=1:raise RuntimeError("actual negative observation mismatch")
                if observed[0]["eventful"]:
                    nx.append(observed[0]["feature"]);nr.append(dict(prompt=p,ticks=r["physical_ticks"],feature_sha=data_sha256(observed[0]["feature"])))
            if not nx:raise RuntimeError("no eventful negative teacher")
            nxx=torch.stack(nx);ny=torch.full((len(nxx),),eos,dtype=torch.long)
            test=[]
            for j,(c,o,v) in enumerate(facts):
                expected=tuple(core.encode_text(v))+(eos,)
                for k,p in (("exact",source(c,o)),("para",para(c,o)),("para2",f"Which code is linked to the {o} in the {c}?")):test.append(SequenceCase(f"{seed}:{j}:{k}",f"{seed}:{j}:{k}",p,"old_holdout",expected))
            for j,c in enumerate(contexts[1:],1):
                o=next(v for v in objects if not any(a==c and b==v for a,b,_ in facts));expected=tuple(core.encode_text("red"))+(eos,)
                test.append(SequenceCase(f"{seed}:{j}:missing_pair",f"{seed}:{j}:missing_pair",source(c,o),"old_holdout",expected))
            for j,o in enumerate(objects):
                for k,p in (("wrong_context",source("airport",o)),("object_only",f"What is the code for the {o}?"),("unknown_object",source(contexts[j],("spoon","vase","towel")[j]))):
                    test.append(SequenceCase(f"{seed}:{j}:{k}",f"{seed}:{j}:{k}",p,"old_holdout",tuple(core.encode_text("red"))+(eos,)))
            results={}
            for arm in ("negative","augmented"):
                if arm=="negative":xx,yy,ww=torch.cat((x,nxx)),torch.cat((y,ny)),torch.cat((torch.ones(len(y),dtype=torch.float64),torch.full((len(ny),),negative_weight,dtype=torch.float64)))
                else:xx,yy,ww=torch.cat((x,ax,nxx)),torch.cat((y,ay,ny)),torch.cat((torch.ones(len(y),dtype=torch.float64),torch.full((len(ay),),.5,dtype=torch.float64),torch.full((len(ny),),negative_weight,dtype=torch.float64)))
                w=fit_weighted(xx,yy,vocab,ridge=.01,weights=ww)
                loop.w_projector.copy_(w);report,obs=actual_recovery_free(core,tuple(test),extra,mode=mode);results[arm]=dict(raw=report,physical=obs);loop.w_projector.copy_(stock)
                print(seed,arm,report["exact"],flush=True)
            return dict(seed=seed,mode=mode,extra=extra,negative_weight=negative_weight,training_ticks=train_ticks,updates=stat["spiking_token_updates"],teacher=rec,augmentation=aug_rec,negative=nr,results=results)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--family",type=int,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    r=run(a.assets,a.family);(d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    groups={}
    for arm,rep in r["results"].items():
        for k in ("exact","para","para2","missing_pair","wrong_context","object_only","unknown_object"):
            rows=[v for v in rep["raw"]["rows"] if v["case_id"].endswith(":"+k)]
            known=k in ("exact","para","para2")
            groups[f"{arm}:{k}"]=dict(n=len(rows),exact=sum(v["completed_exact"] for v in rows) if known else None,first=sum(v["first_correct"] for v in rows) if known else None,immediate_eos=sum(v["immediate_eos"] for v in rows),learned_eos=sum(v["learned_eos"] for v in rows),physical_ticks=sum(v["physical_ticks"] for v in rows))
    s=dict(seed=r["seed"],mode=r["mode"],extra=r["extra"],training_ticks=r["training_ticks"],teacher_ticks=sum(v["cost"]["physical_acquisition_ticks"] for v in r["teacher"]),augmentation_ticks=sum(v["cost"]["physical_acquisition_ticks"] for v in r["augmentation"]),augmentation_eventful=sum(sum(z["eventful"] for z in v["teacher"]) for v in r["augmentation"]),negative_eventful=len(r["negative"]),negative_ticks=sum(v["ticks"] for v in r["negative"]),groups=groups,release_permitted=False);(d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
