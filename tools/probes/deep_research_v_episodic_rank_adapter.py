#!/usr/bin/env python3
"""V199 source-only actual native query address with rank-small episodic residual."""
from __future__ import annotations
import argparse,json,sys,tempfile
from pathlib import Path
from contextlib import contextmanager
from functools import wraps
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from ziwago.research.native_continual import SequenceCase,compute_projector_proposal,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.research.episodic_rank_adapter import EpisodicRankAdapter,SourceAddressGate
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from ziwago.organism.trainer_handoff import data_sha256
@contextmanager
def observe(core,rows):
    name="_language_token_distribution";native=getattr(core,name);had=name in vars(core);prior=vars(core).get(name)
    @wraps(native)
    def watch(q,prefix,pos,*args,**kw):
        if not rows:
            if list(prefix) or pos!=0:raise RuntimeError("no native empty-prefix source")
            rows.append(q.detach().cpu().flatten().clone())
        return native(q,prefix,pos,*args,**kw)
    setattr(core,name,watch)
    try:yield
    finally:
        if had:setattr(core,name,prior)
        else:delattr(core,name)
FACTS=((("wallet","red"),("ladle","blue"),("basket","green"),("brush","white")),(("clock","black"),("bottle","green"),("mirror","white"),("piano","red")))
def prompt(o,v,style):return f"The workshop tag on the {o} reads {v}. What is its color?" if not style else f"The museum label by the {o} says {v}. Name its color."
def para(o,v,style):return f"A {v} tag is attached to the {o} at the workshop. What color?" if not style else f"The {o} at the museum has a {v} label. What color?"
@torch.no_grad()
def run(path,seed,style):
    from tokenizers import Tokenizer
    oracle=Tokenizer.from_file(str(path/"tokenizer.json"))
    with tempfile.TemporaryDirectory(prefix="lane-episode-adapter-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            loop=core.spiking_language_loop;initial=loop.w_projector.clone();cases=[];sources=[];qs=[];caps=[];receipts=[];facts=FACTS[style]
            def encode(p):
                ids=core.encode_text(p)
                if ids!=oracle.encode(" "+p,add_special_tokens=False).ids:raise RuntimeError("BPE mismatch")
                return ids
            for i,(o,v) in enumerate(facts):
                p=prompt(o,v,style);q=encode(p);target=tuple(encode(v))+(core.eos_token_id,);c=SequenceCase(f"{seed}:train:{i}",f"{seed}:train:{i}",p,"old_train",target)
                obs=[]
                with observe(core,obs):a,r=capture_teacher_positions(core,c)
                if len(obs)!=1 or len(a.features)!=2:raise RuntimeError("missing observed native teacher")
                cases.append(c);sources.append(q);qs.append(obs[0]);caps.append(a);receipts.append(dict(index=i,source_ids=q,q_sha256=data_sha256(obs[0]),receipt=r))
            base=compute_projector_proposal(loop,caps)["candidate"];adapters=[EpisodicRankAdapter(base,a.features,a.targets,tuple(loop.token_ids)) for a in caps];bank=SourceAddressGate(sources,torch.stack(qs));rows=[]
            for i,(o,v) in enumerate(facts):
                for kind,p,target in (("exact",prompt(o,v,style),i),("paraphrase",para(o,v,style),i),("object_only",f"What color is the label by the {o}?",i),("contradiction",prompt(o,facts[(i+1)%len(facts)][1],style),None),("unknown",prompt(("guitar","towel","window","bench")[i],v,style),None)):
                    loop.w_projector.copy_(base);obs=[]
                    with observe(core,obs):
                        acq=run_native_generation_probe(core,[GenerationCase(f"{seed}:preflight:{i}:{kind}",f"{seed}:preflight:{i}:{kind}",p,("__acquisition__",))],max_tokens=1)
                    if len(obs)!=1 or not acq["observed_rollout_receipts_verified"]:raise RuntimeError("missing physical query source")
                    query_ids=encode(p);r=bank.select(query_ids,obs[0]);row=dict(index=i,kind=kind,target=target,source_query=query_ids,actual_q_sha256=data_sha256(obs[0]),gate=r,preflight_ticks=acq["physical_ticks"],reports={})
                    if target is not None:
                        c=SequenceCase(f"{seed}:test:{i}:{kind}",f"{seed}:test:{i}:{kind}",p,"old_holdout",cases[i].target_ids)
                        row["reports"]["global"]=score_closed_loop(core,(c,),max_tokens=3)
                        if r["identity"] is not None:
                            for arm,k in (("gated",r["identity"]),("mismatched",(r["identity"]+1)%len(cases))):
                                loop.w_projector.copy_(adapters[k].materialize(base));row["reports"][arm]=score_closed_loop(core,(c,),max_tokens=3)
                    rows.append(row)
            loop.w_projector.copy_(initial)
            return dict(seed=seed,style=style,receipts=receipts,adapter_reports=[a.report() for a in adapters],rows=rows)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);runs=[]
    for seed,style in ((3557,0),(3559,1)):
        r=run(a.assets,seed,style);runs.append(r);print(seed,len(r["rows"]),flush=True);(d/"raw.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n")
    rows=[r for a in runs for r in a["rows"]];metrics={}
    for kind in ("exact","paraphrase","object_only","contradiction","unknown"):
        rr=[r for r in rows if r["kind"]==kind];metrics[kind]=dict(n=len(rr),gate_correct=sum(r["gate"]["identity"] is not None and r["gate"]["identity"]==r["target"] for r in rr),gate_false=sum(r["gate"]["identity"] is not None and r["gate"]["identity"]!=r["target"] for r in rr),lexical_candidates=sum(bool(r["gate"]["lexical"]) for r in rr))
        for arm in ("global","gated","mismatched"):
            v=[r["reports"][arm] for r in rr if arm in r["reports"]];metrics[kind][arm]=dict(n=len(v),exact=sum(r["exact"] for r in v),first=sum(r["first_correct"] for r in v),physical_ticks=sum(r["physical_ticks"] for r in v))
    matched=[r for r in rows if "gated" in r["reports"]]
    s=dict(metrics=metrics,matched_global_exact=sum(r["reports"]["global"]["exact"] for r in matched),matched_gated_exact=sum(r["reports"]["gated"]["exact"] for r in matched),matched_mismatched_exact=sum(r["reports"]["mismatched"]["exact"] for r in matched),teacher_ticks=sum(r["receipt"]["cost"]["physical_acquisition_ticks"] for a in runs for r in a["receipts"]),preflight_ticks=sum(r["preflight_ticks"] for r in rows),adapter_reports=runs[0]["adapter_reports"],release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
