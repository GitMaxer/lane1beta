#!/usr/bin/env python3
"""Actual competing-context pair gate with independently matched teacher/negative captures."""
from __future__ import annotations
import argparse,json,sys,tempfile
from pathlib import Path
from contextlib import nullcontext
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_context_pair_binding import FAMILIES,VALUES,source,para
from tools.probes.deep_research_v_context_native_veto import observe
from tools.probes.deep_research_v_context_eos_physical_recovery import pacing,actual_recovery_free
from ziwago.research.native_continual import SequenceCase
from ziwago.research.active_coverage import capture_with_cost
from ziwago.research.on_policy_rehearsal import observe_features
from ziwago.research.weighted_native_projector import fit_weighted
from ziwago.research.native_source_gate import parse_source_key
from ziwago.research.conjunctive_pair_gate import select
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.native_acceptance_contracts import require_vote_ancestry_contract
FAMILIES=FAMILIES+((("museum","gallery","archive"),("frame","card","label")),)
SEEDS=(4349,4357,4541)
class PairGate:
    def __init__(self,policy):self.policy=tuple(policy)
    def select(self,sources,query,comparisons,invariant):return select(sources,query,comparisons,*self.policy)
@torch.no_grad()
def run(path,f,rule,policy):
    seed=SEEDS[f];contexts,objects=FAMILIES[f];facts=[(contexts[i],objects[j],VALUES[2*i+k]) for i in range(3) for k,j in enumerate((i,(i+1)%3))]
    extra=1;mode="native";gate=PairGate(policy)
    with tempfile.TemporaryDirectory(prefix="lane-matched-pair-teacher-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            require_vote_ancestry_contract(core)
            core.episodic_token_evidence_enabled=True;pairs=[];cases=[];source_map={}
            for j,(c,o,v) in enumerate(facts):
                p=source(c,o);q=core.encode_text(p);y=core.encode_text(v)
                if len(y)!=1 or y[0] in q:raise RuntimeError("answer leak")
                source_map[tuple(q)]=tuple(y)+(core.eos_token_id,)
                pairs.append(TokenizedDialogPair("native-pair-context",q,y));cases.append(SequenceCase(f"{seed}:train:{j}",f"{seed}:train:{j}",p,"old_train",tuple(y)+(core.eos_token_id,)))
            t=core.chemistry.tick;stat=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=["spiking","hippocampus"]);train_ticks=core.chemistry.tick-t
            h=core.life.hippo.episodic;docs={}
            for e in h.episodes:
                pl=e[5];q=parse_source_key(pl);eid=pl["dht_episode_id"]
                if q not in source_map or tuple(pl["target_ids"])!=source_map[q] or eid not in h.vsa_dht.episodes_vsa:raise RuntimeError("native source mismatch")
                docs[eid]=q
            if len(docs)!=6:raise RuntimeError("native owners")
            core.life.hippo.theta.configure("token",3.);loop=core.spiking_language_loop;vocab=tuple(loop.token_ids);stock=loop.w_projector.detach().clone();eos=core.eos_token_id
            negatives=[source("clinic",o) for o in objects]+[source(contexts[0],"helmet"),source(contexts[1],"wallet"),source(contexts[2],"glove")]
            negatives += [f"Tell me the code for the {o}." for o in objects]
            missing0=next(o for o in objects if not any(c==contexts[0] and oo==o for c,oo,v in facts));negatives.append(source(contexts[0],missing0))
            test=[]
            for j,(c,o,v) in enumerate(facts):
                expected=tuple(core.encode_text(v))+(eos,)
                for k,p in (("exact",source(c,o)),("para",para(c,o))):test.append(SequenceCase(f"{seed}:{j}:{k}",f"{seed}:{j}:{k}",p,"old_holdout",expected))
            for j,c in enumerate(contexts[1:],1):
                o=next(v for v in objects if not any(a==c and b==v for a,b,_ in facts));test.append(SequenceCase(f"{seed}:{j}:missing_pair",f"{seed}:{j}:missing_pair",source(c,o),"old_holdout",tuple(core.encode_text("red"))+(eos,)))
            for j,o in enumerate(objects):
                for k,p in (("wrong_context",source("airport",o)),("object_only",f"What is the code for the {o}?"),("unknown_object",source(contexts[j],("spoon","vase","towel")[j]))):
                    test.append(SequenceCase(f"{seed}:{j}:{k}",f"{seed}:{j}:{k}",p,"old_holdout",tuple(core.encode_text("red"))+(eos,)))
            def ctx(p,enabled,scans,votes):
                return observe(core,"adaptive",rule,scans,votes,docs,core.encode_text(p),gate,set()) if enabled else nullcontext()
            acquired={};models={}
            for name in ("stock","matched"):
                enabled=name=="matched";caps=[];rec=[];nx=[];nr=[]
                for c in cases:
                    obs=[];scans=[];votes=[]
                    with ctx(c.prompt,enabled,scans,votes):
                        with pacing(core,extra,obs):a,r=capture_with_cost(core,c,query_preparation_mode=mode)
                    caps.append(a);rec.append(dict(cost=r,teacher=obs[1:],scans=scans,votes=votes))
                for j,p in enumerate(negatives):
                    c=SequenceCase(f"{seed}:negative:{j}",f"{seed}:negative:{j}",p,"old_train",tuple(core.encode_text("red"))+(eos,));scans=[];votes=[]
                    with ctx(p,enabled,scans,votes):
                        with observe_features(core) as observed:r,_=actual_recovery_free(core,(c,),extra,mode=mode,max_tokens=1)
                    if len(observed)!=1:raise RuntimeError("actual negative observation mismatch")
                    z=observed[0];nr.append(dict(prompt=p,ticks=r["physical_ticks"],eventful=z["eventful"],scans=scans,votes=votes))
                    if z["eventful"]:nx.append(z["feature"])
                x=torch.cat([a.features for a in caps]);y=torch.cat([a.targets for a in caps])
                if nx:x=torch.cat((x,torch.stack(nx)));y=torch.cat((y,torch.full((len(nx),),eos,dtype=torch.long)))
                if not len(x):raise RuntimeError("no eventful teacher")
                models[name]=(x,y);acquired[name]=dict(teacher=rec,negative=nr,rows=len(x))
            results={};groups={}
            for fit,pathmode in (("stock","stock"),("stock","gated"),("matched","stock"),("matched","gated")):
                x,y=models[fit];w=fit_weighted(x,y,vocab,ridge=.01,weights=torch.ones(len(y),dtype=torch.float64));loop.w_projector.copy_(w);rr=[]
                for c in test:
                    scans=[];votes=[]
                    with ctx(c.prompt,pathmode=="gated",scans,votes):rep,obs=actual_recovery_free(core,(c,),extra,mode=mode)
                    rr.append(dict(raw=rep["rows"][0],physical=obs,votes=votes,scans=scans))
                name=fit+":"+pathmode;results[name]=rr;loop.w_projector.copy_(stock)
                for k in ("exact","para","missing_pair","wrong_context","object_only","unknown_object"):
                    z=[r["raw"] for r in rr if r["raw"]["case_id"].endswith(":"+k)];known=k in ("exact","para")
                    groups[name+":"+k]=dict(n=len(z),exact=sum(r["completed_exact"] for r in z) if known else None,immediate_eos=sum(r["immediate_eos"] for r in z),eventless=sum(bool(r.get("eventless_decisions")) for r in z),physical_ticks=sum(r["physical_ticks"] for r in z))
                print(seed,name,sum(r["raw"]["completed_exact"] for r in rr),flush=True)
            return dict(seed=seed,contexts=contexts,training_ticks=train_ticks,rule=rule,policy=policy,extra=extra,acquired=acquired,results=results,groups=groups,release_permitted=False)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--family",type=int,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets)
    rule=tuple(json.loads((ROOT/"reports/research/context_address_adaptive_v285/summary.json").read_text())["rule"]);policy=tuple(json.loads((ROOT/"reports/research/context_pair_binding_v296/summary.json").read_text())["policy"])
    r=run(a.assets,a.family,rule,policy);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);(d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    s={k:v for k,v in r.items() if k not in ("acquired","results")};s["acquisition"]={k:dict(rows=v["rows"],teacher_ticks=sum(z["cost"]["physical_acquisition_ticks"] for z in v["teacher"]),negative_ticks=sum(z["ticks"] for z in v["negative"]),negative_eventful=sum(z["eventful"] for z in v["negative"])) for k,v in r["acquired"].items()};(d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
