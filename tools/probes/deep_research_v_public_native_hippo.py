#!/usr/bin/env python3
"""V69 actual native hippocampal-only training and real theta gate trace."""
from __future__ import annotations
import argparse,json,sys,tempfile
from functools import wraps
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
FACTS=(("glove","green"),("bottle","black"),("basket","white"),("mirror","silver"))
def prompt(obj,val):return f"The cellar tag for the {obj} says {val}. What does its tag say?"
def para(obj,val):return f"A {val} tag is on the {obj} in the cellar. Name its color."

def native_query(core,text,expected):
    before=data_sha256(core.export_runtime_state());rows=[];name="_episodic_language_votes";native=getattr(core,name)
    had=name in vars(core);prior=vars(core).get(name)
    @wraps(native)
    def observe(*args,**kwargs):
        result=native(*args,**kwargs)
        meta=core._last_pool_c_meta;out=core.life._last_hippo;theta=core.life.hippo.theta
        prefix=args[1] if len(args)>1 else kwargs.get("prefix",[])
        pred=getattr(out,"predicted_next",None)
        rows.append(dict(prefix=list(prefix),mode=theta.mode,cycle_steps=theta.cycle_steps,theta=float(theta.current_theta()),retrieved=bool(theta._retrieved_in_cycle),
            actual_out_theta=getattr(out,"theta",{}),recall_ids=list(meta.get("recalled_episode_ids",[])),status=meta.get("status"),votes={int(k):float(v) for k,v in result[0].items()},
            actual_source_ids=list(meta.get("mesh_source_episode_ids",[])),predicted_informative=bool(isinstance(pred,torch.Tensor) and (pred-pred.mean()).any()),tick=core.chemistry.tick))
        return result
    with core.evaluation_context():
        start=core.chemistry.tick;setattr(core,name,observe)
        try:
            result=core.pure_neural_generate_response(text,max_tokens=4,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=0,release_adaptation=False)
            elapsed=core.chemistry.tick-start
        finally:
            if had:setattr(core,name,prior)
            elif name in vars(core):delattr(core,name)
    if before!=data_sha256(core.export_runtime_state()):raise RuntimeError("native query rollback mismatch")
    return dict(prompt=text,expected=expected,clock_ticks=elapsed,rows=rows,output=result.get("response",result.get("text","")),route=result.get("generation_route"),
                any_positive=any(x["votes"] for x in rows),any_correct_vote=any(expected is not None and x["votes"] and max(x["votes"],key=x["votes"].get)==expected for x in rows))
@torch.no_grad()
def run(path,seed):
    from tokenizers import Tokenizer
    oracle=Tokenizer.from_file(str(path/"tokenizer.json"))
    with tempfile.TemporaryDirectory(prefix="lane-public-native-hippo-training-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            core.episodic_token_evidence_enabled=True
            before=core.export_runtime_state();anchor=data_sha256(before)
            train=[]
            for obj,val in FACTS:
                p=prompt(obj,val);q=core.encode_text(p);v=core.encode_text(val)
                if q!=oracle.encode(" "+p,add_special_tokens=False).ids or len(v)!=1:raise RuntimeError("BPE oracle mismatch")
                train.append(TokenizedDialogPair("native-hippo-research-authored",q,v))
            start=core.chemistry.tick
            result=core.train_wave_with_neuromodulator_reward(train,wave_idx=1,training_modules=["hippocampus"])
            train_ticks=core.chemistry.tick-start;h=core.life.hippo.episodic
            episodes=[e[5] for e in h.episodes if len(e)>5 and isinstance(e[5],dict)]
            training=dict(native_pairs=result.get("pairs"),tokens=result.get("tokens"),tokens_trained=result.get("tokens_trained"),pair_training_status_counts=result.get("pair_training_status_counts"),actual_train_ticks=train_ticks,
                    ca3_n_stored=h.n_stored,dht_resident=len(h.vsa_dht.episodes_vsa),payloads=len(episodes),payload_prediction_count=sum(isinstance(e.get("query_ca3_prediction"),torch.Tensor) for e in episodes),sequence_nonzero=int(h.w_ca3_seq.count_nonzero()))
            if not h.vsa_dht.episodes_vsa:raise RuntimeError("native hippocampal writer stored no episodes")
            state=core.export_runtime_state();digest=data_sha256(state);rows=[]
            for arm,cycle in (("stock",None),("token3",3.),("token12",12.)):
                core.load_runtime_state(state,remove_missing_attributes=True)
                if data_sha256(core.export_runtime_state())!=digest:raise RuntimeError("unmatched native trained state")
                if cycle is not None:core.life.hippo.theta.configure("token",cycle)
                for j,(obj,val) in enumerate(FACTS):
                    target=core.encode_text(val)[0]
                    for kind,p,expected in (("exact",prompt(obj,val),target),("paraphrase",para(obj,val),target),("contradiction",prompt(obj,FACTS[(j+1)%len(FACTS)][1]),None)):
                        if core.encode_text(p)!=oracle.encode(" "+p,add_special_tokens=False).ids:raise RuntimeError("BPE oracle mismatch")
                        r=native_query(core,p,expected);r.update(arm=arm,kind=kind,index=j);rows.append(r)
            core.load_runtime_state(before,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("final owner rollback mismatch")
            return dict(seed=seed,training=training,rows=rows,release_permitted=False)
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--seed",type=int,default=1559);a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);r=run(a.assets,a.seed)
    (d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    metrics={}
    for arm in ("stock","token3","token12"):
        for kind in ("exact","paraphrase","contradiction"):
            v=[x for x in r["rows"] if (x["arm"],x["kind"])==(arm,kind)]
            metrics[f"{arm}:{kind}"]=dict(n=len(v),any_positive=sum(x["any_positive"] for x in v),any_correct_vote=sum(x["any_correct_vote"] for x in v),physical_ticks=sum(x["clock_ticks"] for x in v),
               actual_vote_calls=sum(len(x["rows"]) for x in v),actual_recalled_calls=sum(bool(z["recall_ids"]) for x in v for z in x["rows"]),predicted_informative_calls=sum(z["predicted_informative"] for x in v for z in x["rows"]))
    (d/"summary.json").write_text(json.dumps(dict(training=r["training"],metrics=metrics),indent=2,allow_nan=False)+"\n");print(r["training"],metrics)
if __name__=="__main__":main()
