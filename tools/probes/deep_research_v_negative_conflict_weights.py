#!/usr/bin/env python3
"""Actual native matched gate negative geometry weighting and equal-mass control."""
from __future__ import annotations
import argparse,json,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_context_native_veto import FAMILIES,VALUES,SEEDS,source,paraphrase,observe
from tools.probes.deep_research_v_context_negative_ledger import negative
from ziwago.research.native_continual import SequenceCase,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.research.native_source_gate import parse_source_key
from ziwago.research.conjunctive_source_gate import ConjunctiveSourceGate
from ziwago.research.weighted_native_projector import fit_weighted
from ziwago.research.negative_conflict_weights import negative_weights
from ziwago.app.data import TokenizedDialogPair

# Independent lexical reserve family not present in the V294 source policy.
FAMILIES=FAMILIES+(("museum",("statue","frame","painting","ticket","lamp","bench","glass","canvas")),)
SEEDS=SEEDS+(4283,)
@torch.no_grad()
def run(path,f,rule,gate,invariant):
    seed=SEEDS[f];context,objects=FAMILIES[f];facts=list(zip(objects,VALUES))
    with tempfile.TemporaryDirectory(prefix="lane-weighted-veto-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            core.episodic_token_evidence_enabled=True;pairs=[];cases=[];source_map={}
            for j,(o,v) in enumerate(facts):
                p=source(context,o);q=core.encode_text(p);y=core.encode_text(v)
                if len(y)!=1 or y[0] in q:raise RuntimeError("answer leak")
                pairs.append(TokenizedDialogPair("native-context-address",q,y));cases.append(SequenceCase(f"{seed}:train:{j}",f"{seed}:train:{j}",p,"old_train",tuple(y)+(core.eos_token_id,)));source_map[tuple(q)]=tuple(y)+(core.eos_token_id,)
            start=core.chemistry.tick;stat=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=["spiking","hippocampus"]);ticks=core.chemistry.tick-start
            h=core.life.hippo.episodic;owners={}
            for e in h.episodes:
                pl=e[5];q=parse_source_key(pl);eid=pl["dht_episode_id"]
                if q not in source_map or tuple(pl["target_ids"])!=source_map[q] or eid not in h.vsa_dht.episodes_vsa:raise RuntimeError("native source mismatch")
                owners[tuple(q)]=eid
            if len(owners)!=len(facts):raise RuntimeError("native source owner coverage")
            source_docs={eid:q for q,eid in owners.items()}
            core.life.hippo.theta.configure("token",3.);loop=core.spiking_language_loop;vocab=tuple(loop.token_ids);caps=[];rec=[];neg=[];negative_caps=[]
            for c in cases:
                scans=[];votes=[]
                with observe(core,"adaptive",rule,scans,votes,source_docs,core.encode_text(c.prompt),gate,invariant):a,r=capture_teacher_positions(core,c)
                rec.append(r)
                if len(a.features):caps.append((a,torch.where(a.targets==core.eos_token_id,.25,1.).double()))
            for j,(o,v) in enumerate(facts[:4]):
                for p in (source("clinic" if j%2==0 else "warehouse",o),f"Tell me the code for the {o}.",source(context,("helmet","wallet","glove","radio")[j])):
                    scans=[];votes=[]
                    with observe(core,"adaptive",rule,scans,votes,source_docs,core.encode_text(p),gate,invariant):z,r=negative(core,p,f"{seed}:negative:{len(neg)}","old_train")
                    neg.append(r)
                    if z is not None:negative_caps.append((z[0],z[1]))
            x=torch.cat([a.features for a,w in caps]);y=torch.cat([a.targets for a,w in caps]);ww=torch.cat([w for a,w in caps])
            nx=torch.cat([a.features for a,w in negative_caps]);ny=torch.cat([a.targets for a,w in negative_caps])
            aw,overlap=negative_weights(x[y!=core.eos_token_id],nx);rows={};groups={};stock=loop.w_projector.detach().clone()
            for arm,weights in (("unit",torch.ones(len(nx),dtype=torch.float64)),("overlap",aw),("equal_mass",torch.full((len(nx),),float(aw.mean()),dtype=torch.float64))):
                w=fit_weighted(torch.cat((x,nx)),torch.cat((y,ny)),vocab,ridge=.01,weights=torch.cat((ww,weights)));loop.w_projector.copy_(w);rr=[]
                for j,(o,v) in enumerate(facts[:4]):
                    expected=tuple(core.encode_text(v))+(core.eos_token_id,);eid=owners[tuple(core.encode_text(source(context,o)))]
                    for kind,p in (("exact",source(context,o)),("para",paraphrase(context,o)),("wrong_context",source("airport",o)),("object_only",f"What is the code for the {o}?"),("unknown_object",source(context,("spoon","vase","towel","pencil")[j]))):
                        case=SequenceCase(f"{seed}:{j}:{kind}",f"{seed}:{j}:{kind}",p,"old_holdout",expected)
                        scans=[];votes=[]
                        with observe(core,"adaptive",rule,scans,votes,source_docs,core.encode_text(p),gate,invariant):gated=score_closed_loop(core,(case,),max_tokens=3)
                        rr.append(dict(kind=kind,prompt=p,expected_source=eid if kind in ("exact","para") else None,raw=gated["rows"][0],votes=votes,scans=scans))
                rows[arm]=rr;loop.w_projector.copy_(stock)
                for kind in ("exact","para","wrong_context","object_only","unknown_object"):
                    z=[r["raw"] for r in rr if r["kind"]==kind];known=kind in ("exact","para")
                    groups[f"{arm}:{kind}"]=dict(n=len(z),exact=sum(r["completed_exact"] for r in z) if known else None,immediate_eos=sum(r["immediate_eos"] for r in z),physical_ticks=sum(r["physical_ticks"] for r in z))
                print(seed,arm,sum(r["raw"]["completed_exact"] for r in rr),flush=True)
            return dict(seed=seed,family=context,actual_train_ticks=ticks,teacher_ticks=sum(r["cost"]["physical_acquisition_ticks"] for r in rec),negative_ticks=sum(v["ticks"] for v in neg),negative_eventful=sum(v["eventful"] for v in neg),overlap=overlap,groups=groups,rows=rows,teacher_acquisition_mode="frozen_native_veto",release_permitted=False)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--family",type=int,required=True);q.add_argument("--policy",type=Path,required=True);q.add_argument("--gate",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);rule=tuple(json.loads(a.policy.read_text())["rule"]);g=json.loads(a.gate.read_text());gate=ConjunctiveSourceGate(**g["policy"]);invariant=set(g["invariant_ids"])
    r=run(a.assets,a.family,rule,gate,invariant);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    s={k:v for k,v in r.items() if k!="rows"};(d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
