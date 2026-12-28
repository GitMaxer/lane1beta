#!/usr/bin/env python3
"""Actual native 6 competing within-owner context/item bindings; one-token receipt."""
from __future__ import annotations
import argparse,json,sys,tempfile,itertools
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_public_vote_selective import query
from ziwago.research.native_source_gate import parse_source_key
from ziwago.research.conjunctive_pair_gate import select,pair_index
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
FAMILIES=((("theater","hotel","school"),("badge","key","card")),(("station","library","factory"),("box","tag","ticket")))
VALUES=("red","blue","green","black","white","gold")
def source(c,o):return f"At the {c}, what is the assigned code for the {o}?"
def para(c,o):return f"Name the code assigned to the {o} at the {c}."
@torch.no_grad()
def run(path,f):
    from tokenizers import Tokenizer
    oracle=Tokenizer.from_file(str(path/"tokenizer.json"));seed=(4349,4357)[f];contexts,objects=FAMILIES[f]
    facts=[(contexts[i],objects[j],VALUES[2*i+k]) for i in range(3) for k,j in enumerate((i,(i+1)%3))]
    with tempfile.TemporaryDirectory(prefix="lane-conj-pair-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            core.episodic_token_evidence_enabled=True;initial=core.export_runtime_state();anchor=data_sha256(initial)
            def encode(p):
                ids=core.encode_text(p)
                if ids!=oracle.encode(" "+p,add_special_tokens=False).ids:raise RuntimeError("BPE mismatch")
                return ids
            pairs=[];source_map={}
            for c,o,v in facts:
                q=encode(source(c,o));target=encode(v)
                if len(target)!=1 or target[0] in q:raise RuntimeError("answer leak")
                source_map[tuple(q)]=tuple(target)+(core.eos_token_id,);pairs.append(TokenizedDialogPair("native-pair-context",q,target))
            start=core.chemistry.tick;core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=["spiking","hippocampus"])
            h=core.life.hippo.episodic;ticks=core.chemistry.tick-start;docs={};owners={}
            for e in h.episodes:
                pl=e[5];q=parse_source_key(pl);eid=pl["dht_episode_id"]
                if q not in source_map or tuple(pl["target_ids"])!=source_map[q] or eid not in h.vsa_dht.episodes_vsa:raise RuntimeError("native source mismatch")
                docs[eid]=q;owners[q]=eid
            if len(docs)!=6:raise RuntimeError("native 6 owner mismatch")
            core.life.hippo.theta.configure("token",3.);rows=[]
            for c,o,v in facts:
                eid=owners[tuple(encode(source(c,o)))];missing=next(z for z in objects if not any(a==c and b==z for a,b,_ in facts))
                for kind,p,target in (("exact",source(c,o),eid),("paraphrase",para(c,o),eid),("missing_pair",source(c,missing),None),("object_only",f"What is the code for the {o}?",None)):
                    r=query(core,p,target);r.update(kind=kind,query=encode(p),prompt=p);rows.append(r)
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("rollback")
            return dict(seed=seed,docs=docs,rows=rows,training_ticks=ticks,pair_counts={k:len(v) for k,v in pair_index(docs).items()})
        finally:core.close()
def score(r,policy):
    docs={int(k):v for k,v in r["docs"].items()};by={};total=dict(correct=0,wrong=0,novel_false=0)
    for x in r["rows"]:
        a=select(docs,x["query"],x["comparisons"],*policy);t=x["target_episode"];m=by.setdefault(x["kind"],dict(n=0,correct=0,wrong=0,novel_false=0,native_owner=0,native_positive=0));m["n"]+=1;m["native_owner"]+=t is not None and t in x["native_source_ids"];m["native_positive"]+=bool(x["native_source_ids"])
        if a is None:continue
        k="novel_false" if t is None else "correct" if a==t else "wrong";m[k]+=1;total[k]+=1
    return dict(**total,by_kind=by)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    cal=run(a.assets,0);(d/"calibration.json").write_text(json.dumps(cal,indent=2)+"\n");print("cal",flush=True)
    grid=[(p,score(cal,p)) for p in itertools.product((.5,.75,1.),(.5,.75,1.),(0.,.01,.05,.1),(1,2))]
    feasible=[(p,m) for p,m in grid if not m["wrong"] and not m["novel_false"]];policy,m=max(feasible,key=lambda z:(z[1]["correct"],*z[0]))
    reserve=run(a.assets,1);(d/"reserve.json").write_text(json.dumps(reserve,indent=2)+"\n")
    s=dict(policy=policy,calibration=m,reserve=score(reserve,policy),pair_counts=[cal["pair_counts"],reserve["pair_counts"]],actual_training_ticks=cal["training_ticks"]+reserve["training_ticks"],actual_query_ticks=sum(r["actual_ticks"] for v in (cal,reserve) for r in v["rows"]),release_permitted=False);(d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
