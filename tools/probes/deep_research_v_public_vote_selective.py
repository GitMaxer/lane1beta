#!/usr/bin/env python3
"""V73 actual positive native vote owner receipts, selective shadow calibration."""
from __future__ import annotations
import argparse,json,sys,tempfile
from dataclasses import asdict
from functools import wraps
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.native_vote_audit import fit,evaluate
FACTS=(("jar","red"),("spoon","blue"),("sack","green"),("chair","black"))
def prompt(obj,val):return f"The depot sticker for the {obj} says {val}. What does its sticker say?"
def para(obj,val):return f"A {val} sticker is on the {obj} at the depot. Name the color."
@torch.no_grad()
def query(core,text,target_episode):
    before=data_sha256(core.export_runtime_state());rows=[];name="_episodic_language_votes";native=getattr(core,name)
    had=name in vars(core);prior=vars(core).get(name)
    @wraps(native)
    def watch(*args,**kw):
        result=native(*args,**kw);prefix=args[1] if len(args)>1 else kw.get("prefix",[])
        if list(prefix):return result
        h=core.life.hippo.episodic;meta=core._last_pool_c_meta;diag=meta["retrieval_diagnostics"]
        comparisons=[]
        for c in diag.get("episode_comparisons",[]):
            if c["status"]!="positive":continue
            ep=c["dht_episode_id"];owner=[e[5] for e in h.episodes if len(e)>5 and isinstance(e[5],dict) and e[5].get("dht_episode_id")==ep]
            current=ep in h.vsa_dht.episodes_vsa and len(owner)==1
            comparisons.append(dict(c,current_owner=current,target_ids=owner[0]["target_ids"] if current else []))
        rows.append(dict(status=meta["status"],actual_recalled=meta["recalled_episode_ids"],comparisons=comparisons,native_votes={int(k):float(v) for k,v in result[0].items()},
                         native_source_ids=meta["mesh_source_episode_ids"],theta=float(core.life.hippo.theta.current_theta())))
        return result
    with core.evaluation_context():
        start=core.chemistry.tick;setattr(core,name,watch)
        try:
            result=core.pure_neural_generate_response(text,max_tokens=1,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=0,release_adaptation=False)
            elapsed=core.chemistry.tick-start
        finally:
            if had:setattr(core,name,prior)
            elif name in vars(core):delattr(core,name)
    if len(rows)!=1 or data_sha256(core.export_runtime_state())!=before:raise RuntimeError("actual empty-prefix receipt/rollback mismatch")
    return dict(rows[0],target_episode=target_episode,actual_ticks=elapsed,output=result.get("response",result.get("text","")))
@torch.no_grad()
def run(path,seed):
    from tokenizers import Tokenizer
    oracle=Tokenizer.from_file(str(path/"tokenizer.json"))
    with tempfile.TemporaryDirectory(prefix="lane-public-vote-select-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            core.episodic_token_evidence_enabled=True;initial=core.export_runtime_state();anchor=data_sha256(initial)
            pairs=[]
            for obj,val in FACTS:
                p=prompt(obj,val);q=core.encode_text(p);v=core.encode_text(val)
                if q!=oracle.encode(" "+p,add_special_tokens=False).ids or len(v)!=1:raise RuntimeError("BPE mismatch")
                pairs.append(TokenizedDialogPair("native-hippo-select-authored",q,v))
            start=core.chemistry.tick;stats=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=["hippocampus"])
            h=core.life.hippo.episodic;train_ticks=core.chemistry.tick-start
            owners={e[5]["target_ids"][0]:e[5]["dht_episode_id"] for e in h.episodes if len(e)>5 and isinstance(e[5],dict)}
            if len(owners)!=4 or len(h.vsa_dht.episodes_vsa)!=4:raise RuntimeError("native stored owners mismatch")
            core.life.hippo.theta.configure("token",3.);rows=[]
            for j,(obj,val) in enumerate(FACTS):
                ep=owners[core.encode_text(val)[0]]
                for kind,p,target in (("exact",prompt(obj,val),ep),("paraphrase",para(obj,val),ep),("novel",prompt(obj,FACTS[(j+1)%4][1]),None)):
                    if core.encode_text(p)!=oracle.encode(" "+p,add_special_tokens=False).ids:raise RuntimeError("BPE mismatch")
                    r=query(core,p,target);r.update(seed=seed,index=j,kind=kind,prompt=p);rows.append(r)
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("final owner rollback mismatch")
            return dict(seed=seed,training_ticks=train_ticks,tokens_trained=int(stats.get("tokens_trained",0)),pairs=stats.get("pairs"),rows=rows)
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    cal_runs=[run(a.assets,s) for s in (1607,1609)];cal=[q for r in cal_runs for q in r["rows"]]
    (policy,m),ng=fit(cal)
    (d/"calibration.json").write_text(json.dumps(dict(policy=asdict(policy),metrics=m,grid_count=ng,runs=cal_runs),indent=2,allow_nan=False)+"\n")
    print("calibrated",asdict(policy),m,flush=True)
    test_runs=[run(a.assets,s) for s in (1613,1619)];test=[q for r in test_runs for q in r["rows"]]
    (d/"raw.json").write_text(json.dumps(dict(calibration=cal_runs,test=test_runs,release_permitted=False),indent=2,allow_nan=False)+"\n")
    def native(rows):
        by={}
        for q in rows:
            k=by.setdefault(q["kind"],dict(n=0,positive=0,correct_owner_present=0));k["n"]+=1;k["positive"]+=bool(q["native_votes"]);k["correct_owner_present"]+=q["target_episode"] is not None and q["target_episode"] in q["native_source_ids"]
        return by
    summary=dict(policy=asdict(policy),calibration=m,test=evaluate(policy,test),native_calibration=native(cal),native_test=native(test),
        actual_training_ticks=sum(r["training_ticks"] for r in cal_runs+test_runs),actual_query_ticks=sum(r["actual_ticks"] for r in cal+test))
    (d/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n");print(summary)
if __name__=="__main__":main()
