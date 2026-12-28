#!/usr/bin/env python3
"""V65 actual native public BPE query address, DHT ranking vs actual vote gate."""
from __future__ import annotations
import argparse,json,sys,tempfile
from functools import wraps
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from ziwago.research.vector_dht_scan import compile_dht,current,retrieve
from ziwago.research.soft_dht_scan import retrieve as soft_retrieve
from ziwago.organism.trainer_handoff import data_sha256

FACTS=(("kettle","copper"),("lantern","silver"),("dish","gold"),("vase","stone"),("scarf","red"),("coat","blue"))

def training_prompt(thing,value):return f"The workshop label for the {thing} reads {value}. What is on the label?"
def paraphrase(thing,value):return f"In the workshop, {value} is written on the {thing} label. Name it."

@torch.no_grad()
def observe(core,prompt,snapshot=None):
    before=data_sha256(core.export_runtime_state());rows=[];name="_language_token_distribution";native=getattr(core,name)
    had=name in vars(core);prior=vars(core).get(name)
    @wraps(native)
    def observer(*args,**kwargs):
        first=not rows
        if first:
            q=args[0] if args else kwargs["q_vec"];prefix=args[1] if len(args)>1 else kwargs["prefix"]
            if list(prefix):raise RuntimeError("expected first native empty prefix")
            life=core.life;out=life._last_hippo;h=life.hippo.episodic
            if out is None or any(not isinstance(getattr(out.hippo,n,None),torch.Tensor) for n in ("ec","dg","ca3")):
                raise RuntimeError("native query has no hippocampal address receipt")
            ec,dg,ca3=(getattr(out.hippo,n).detach().clone() for n in ("ec","dg","ca3"));ctx=h._context_ema.detach().clone()
            addr=h.modality_codes(ec,dg,ca3,context=ctx)
            q=q.detach().clone();pred=out.predicted_next.detach().clone() if isinstance(out.predicted_next,torch.Tensor) else None
            votes,status,diag=life.hippo.language_evidence(out,q,[],return_diagnostics=True,capture_vote_ancestry=True)
            row=dict(q=q,ec=ec,dg=dg,ca3=ca3,context=ctx,predicted=pred,address=addr,votes={int(k):float(v) for k,v in votes.items()},
                native_vote_status=status,actual_recalled=list(out.recalled_episode_ids),actual_recall_scores=list(out.recall_scores),
                vote_owner_ids=diag.get("vote_owner_episode_ids",{}),tick=core.chemistry.tick)
            if snapshot is not None:
                if not current(h.vsa_dht,snapshot):raise RuntimeError("native DHT receipt changed before query")
                native_rank=h.vsa_dht.retrieve_multiprobe(addr,ca1_mismatch=.3,top_k=5)
                exact=retrieve(snapshot,addr);soft=soft_retrieve(snapshot,addr,radius=4)
                row["rank"]={a:dict(ids=r["top_episode_ids"],scores=r["top_scores"]) for a,r in (("native_direct",native_rank),("exact",exact),("soft4",soft))}
            rows.append(row)
        result=native(*args,**kwargs)
        if first:rows[0]["decoder_ticks"]=core.chemistry.tick-rows[0]["tick"]
        return result
    with core.evaluation_context():
        setattr(core,name,observer)
        try:
            result=core.pure_neural_generate_response(prompt,max_tokens=1,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=0,release_adaptation=False)
        finally:
            if had:setattr(core,name,prior)
            elif name in vars(core):delattr(core,name)
    if len(rows)!=1 or data_sha256(core.export_runtime_state())!=before:raise RuntimeError("query owner restore mismatch")
    if result.get("generation_route")!="beam_decoder":raise RuntimeError("not native decoder")
    r=rows[0];r["route"]=result.get("generation_route");r["physical_ticks"]=r["tick"] # absolute clock at first native call, caller captures delta
    r["actual_output"]=result.get("response",result.get("text",""))
    return r
@torch.no_grad()
def run(path,seed):
    from tokenizers import Tokenizer
    oracle=Tokenizer.from_file(str(path/"tokenizer.json"))
    with tempfile.TemporaryDirectory(prefix="lane-public-episodic-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            core.episodic_token_evidence_enabled=True # isolated native real gate, never deployed
            initial=core.export_runtime_state();anchor=data_sha256(initial);receipts=[];stored=[];rows=[]
            for j,(thing,value) in enumerate(FACTS):
                p=training_prompt(thing,value)
                if core.encode_text(p)!=oracle.encode(" "+p,add_special_tokens=False).ids:raise RuntimeError("BPE oracle mismatch")
                start=core.chemistry.tick;r=observe(core,p);target=core.encode_text(value)+[core.eos_token_id]
                h=core.life.hippo.episodic;ep=h.vsa_dht.next_ep_id
                payload=dict(query=r["q"].flatten(),target_ids=target,key=f"{seed}:{j}:observed")
                if r["predicted"] is not None and r["predicted"].numel()==h.cfg.n_ca3:payload["query_ca3_prediction"]=r["predicted"].flatten()
                if not core.life.hippo.store_episode(r["ec"],r["dg"],r["ca3"],error=.5,uncertainty=.3,language_payload=payload,context=r["context"]):raise RuntimeError("native observed DHT store refused")
                stored.append(ep)
                receipts.append(dict(index=j,episode=ep,prompt=p,targets=target,address_sha256=data_sha256(r["address"]),query_sha256=data_sha256(r["q"]),predicted_sha256=data_sha256(r["predicted"]) if r["predicted"] is not None else None,query_preparation_ticks=r["tick"]-start,decoder_ticks=r["decoder_ticks"]))
            snap=compile_dht(core.life.hippo.episodic.vsa_dht)
            for j,(thing,value) in enumerate(FACTS):
                for kind,p in (("exact",training_prompt(thing,value)),("paraphrase",paraphrase(thing,value)),("contradiction",training_prompt(thing,FACTS[(j+1)%len(FACTS)][1]))):
                    if core.encode_text(p)!=oracle.encode(" "+p,add_special_tokens=False).ids:raise RuntimeError("BPE oracle mismatch")
                    start=core.chemistry.tick;r=observe(core,p,snap);target=stored[j] if kind!="contradiction" else None
                    rows.append(dict(seed=seed,index=j,kind=kind,prompt=p,target_episode=target,rank=r["rank"],actual_recalled=r["actual_recalled"],actual_vote_status=r["native_vote_status"],
                         votes=r["votes"],vote_owner_ids=r["vote_owner_ids"],query_sha256=data_sha256(r["q"]),address_sha256=data_sha256(r["address"]),query_preparation_ticks=r["tick"]-start,decoder_ticks=r["decoder_ticks"],output=r["actual_output"]))
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("final owner rollback mismatch")
            return dict(seed=seed,receipts=receipts,rows=rows,release_permitted=False)
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[1493,1499]);a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);runs=[]
    for seed in a.seeds:
        r=run(a.assets,seed);runs.append(r);(d/"raw.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n")
        print(seed,{x["actual_vote_status"] for x in r["rows"]},flush=True)
    metrics={}
    for kind in ("exact","paraphrase","contradiction"):
        v=[x for r in runs for x in r["rows"] if x["kind"]==kind]
        metrics[kind]=dict(n=len(v),actual_native_recalled=sum(x["target_episode"] in x["actual_recalled"] for x in v),positive_votes=sum(bool(x["votes"]) for x in v),gate_status={s:sum(x["actual_vote_status"]==s for x in v) for s in sorted({x["actual_vote_status"] for x in v})},
          ranks={arm:dict(top1=sum(bool(x["rank"][arm]["ids"]) and x["rank"][arm]["ids"][0]==x["target_episode"] for x in v),top5=sum(x["target_episode"] in x["rank"][arm]["ids"] for x in v)) for arm in ("native_direct","exact","soft4")})
    (d/"summary.json").write_text(json.dumps(dict(metrics=metrics,stored=sum(len(r["receipts"]) for r in runs),query_preparation_ticks=sum(x["query_preparation_ticks"] for r in runs for x in r["receipts"]+r["rows"]),decoder_ticks=sum(x["decoder_ticks"] for r in runs for x in r["receipts"]+r["rows"])),indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
