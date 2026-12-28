#!/usr/bin/env python3
"""V110: lexical evidence can only veto positive native DHT votes."""
from __future__ import annotations
import argparse,json,sys,tempfile
from dataclasses import asdict
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_public_vote_selective import query
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.native_source_gate import SourceGate,parse_source_key
from ziwago.research.native_vote_audit import evaluate
FACTS=((("crate","red"),("ladder","blue"),("basket","green"),("door","white")),(("clock","black"),("bottle","green"),("mirror","white"),("piano","red")))
def prompt(obj,val,f):return f"The workshop tag on the {obj} says {val}. What does its tag say?" if not f else f"A museum label by the {obj} reads {val}. Name its label color."
def para(obj,val,f):return f"A {val} tag is attached to the {obj} at the workshop. Name the color." if not f else f"The {obj} at the museum has a {val} label. What color?"
@torch.no_grad()
def run(path,seed,f):
    from tokenizers import Tokenizer
    oracle=Tokenizer.from_file(str(path/"tokenizer.json"))
    with tempfile.TemporaryDirectory(prefix="lane-source-gate-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            core.episodic_token_evidence_enabled=True;initial=core.export_runtime_state();anchor=data_sha256(initial)
            facts=FACTS[f];pairs=[];source_map={}
            def encode(p):
                ids=core.encode_text(p)
                if ids!=oracle.encode(" "+p,add_special_tokens=False).ids:raise RuntimeError("BPE mismatch")
                return ids
            for obj,val in facts:
                q=encode(prompt(obj,val,f));v=encode(val)
                if len(v)!=1:raise RuntimeError("target not single token")
                pairs.append(TokenizedDialogPair("native-hippo-source-gate",q,v));source_map[tuple(q)]=tuple(v)+(core.eos_token_id,)
            start=core.chemistry.tick;stats=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=["hippocampus"])
            h=core.life.hippo.episodic;train_ticks=core.chemistry.tick-start;owners={};sources={}
            for e in h.episodes:
                pl=e[5];q=parse_source_key(pl);eid=pl["dht_episode_id"]
                if q not in source_map or tuple(pl["target_ids"])!=source_map[q] or eid not in h.vsa_dht.episodes_vsa:raise RuntimeError(f"native source mismatch {q=} target={pl['target_ids']} {source_map=} {eid=}")
                owners[tuple(q)]=eid;sources[eid]=q
            if len(owners)!=len(facts) or len(sources)!=len(facts):raise RuntimeError("native source owner count")
            core.life.hippo.theta.configure("token",3.);rows=[]
            for j,(obj,val) in enumerate(facts):
                ep=owners[tuple(encode(prompt(obj,val,f)))];bad=facts[(j+1)%4][1];unknown=("guitar","towel","window","bench")[j]
                for kind,p,target in (("exact",prompt(obj,val,f),ep),("paraphrase",para(obj,val,f),ep),("object_only",f"What color is the tag by the {obj}?",ep),("contradiction",prompt(obj,bad,f),None),("unknown_object",prompt(unknown,val,f),None)):
                    ids=encode(p);r=query(core,p,target);r.update(seed=seed,index=j,kind=kind,prompt=p,sources=sources,source_query=ids);rows.append(r)
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("final owner rollback mismatch")
            return dict(seed=seed,template=f,training_ticks=train_ticks,rows=rows)
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    cal_runs=[run(a.assets,s,0) for s in (2153,2159)];cal=[q for r in cal_runs for q in r["rows"]]
    grid=[]
    for recall in (0.,.5,.75,1.):
        for purity in (.5,.75,1.):
            for minimum in (1,2,3,4):
                for strength in (0.,.01,.05,.1):
                    po=SourceGate(recall,purity,minimum,strength);grid.append((po,evaluate(po,cal)))
    feasible=[(p,m) for p,m in grid if not m["wrong"] and not m["novel_false"]]
    po,m=max(feasible,key=lambda z:(z[1]["correct"],z[0].recall,z[0].purity,z[0].minimum,z[0].strength))
    print("calibrated",asdict(po),m,flush=True)
    test_runs=[run(a.assets,s,1) for s in (2161,2179)];test=[q for r in test_runs for q in r["rows"]]
    (d/"raw.json").write_text(json.dumps(dict(calibration=cal_runs,test=test_runs,release_permitted=False),indent=2,allow_nan=False)+"\n")
    def native(rows):
        by={}
        for q in rows:
            k=by.setdefault(q["kind"],dict(n=0,positive=0,correct_owner_present=0));k["n"]+=1;k["positive"]+=bool(q["native_votes"]);k["correct_owner_present"]+=q["target_episode"] is not None and q["target_episode"] in q["native_source_ids"]
        return by
    summary=dict(policy=asdict(po),calibration=m,test=evaluate(po,test),grid_count=len(grid),native_calibration=native(cal),native_test=native(test),
        actual_training_ticks=sum(r["training_ticks"] for r in cal_runs+test_runs),actual_query_ticks=sum(r["actual_ticks"] for r in cal+test),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n");print(summary)
if __name__=="__main__":main()
