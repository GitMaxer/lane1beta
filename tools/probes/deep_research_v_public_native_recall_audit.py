#!/usr/bin/env python3
"""V70 actual native verify/DHT/PPR call receipts, diagnostic shadow only."""
from __future__ import annotations
import argparse,json,sys,tempfile
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_public_native_hippo import native_query
from ziwago.app.data import TokenizedDialogPair
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from ziwago.research.vector_dht_scan import compile_dht,retrieve
from ziwago.research.soft_dht_scan import retrieve as soft_retrieve
from ziwago.organism.trainer_handoff import data_sha256
FACTS=(("helmet","red"),("jacket","blue"),("shelf","green"),("bench","white"))
def prompt(obj,val):return f"The station tag for the {obj} says {val}. What does its tag say?"
def para(obj,val):return f"A {val} tag is on the {obj} in the station. Name its color."

@contextmanager
def observe_recall(core):
    vc=DualHippocampus.verify;dc=SBCVSAShardedHippocampus.retrieve_multiprobe;pc=SBCVSAShardedHippocampus.ppr_associative_recall
    rows=[];stack=[];ppr_depth=0
    @wraps(vc)
    def verify(self,*args,**kw):
        if self is not core.life.hippo:return vc(self,*args,**kw)
        ec=args[0] if args else kw["query_ec"];dg=kw.get("dg");ca3=kw.get("ca3")
        row=dict(tick=core.chemistry.tick,local_tick=self.tick_n,theta_before=float(self.theta.current_theta()),spent_before=bool(self.theta._retrieved_in_cycle),
            query_ec_sha256=data_sha256(ec),dg_sha256=data_sha256(dg) if dg is not None else None,ca3_sha256=data_sha256(ca3) if ca3 is not None else None,
            context_sha256=data_sha256(self.episodic._context_ema),calls=[])
        stack.append(row)
        try:
            result=vc(self,*args,**kw)
            row.update(gate=result["theta_gate"],recall_ids=result["recalled_episode_ids"],recall_scores=result["recall_scores"],ppr_status=result["ppr_status"],spent_after=bool(self.theta._retrieved_in_cycle))
            rows.append(row);return result
        finally:stack.pop()
    @wraps(dc)
    def dht(self,*args,**kw):
        result=dc(self,*args,**kw)
        if stack and self is core.life.hippo.episodic.vsa_dht:
            codes=args[0] if args else kw["query_slot_codes"]
            mismatch=kw.get("ca1_mismatch",args[1] if len(args)>1 else .25)
            row=dict(kind="ppr_fallback_dht" if ppr_depth else "direct_dht",mismatch=float(mismatch),query_codes=codes,query_sha256=data_sha256(codes),
                native_ids=result["top_episode_ids"],native_scores=result["top_scores"],n_probes=result["n_probes_used"],inspected=result["inspected_records"])
            if self.episodes_vsa:
                snap=compile_dht(self);d=retrieve(snap,codes,top_k=5);s=soft_retrieve(snap,codes,radius=4,top_k=5)
                row.update(exact_ids=d["top_episode_ids"],exact_scores=d["top_scores"],soft_ids=s["top_episode_ids"],soft_scores=s["top_scores"],
                     addresses={str(ep):[float(self.block_similarity(q,c,sparse_activity=(i==1))) for i,(q,c) in enumerate(zip(codes,addr))] for ep,addr in self.episode_slot_codes.items()})
            stack[-1]["calls"].append(row)
        return result
    @wraps(pc)
    def ppr(self,*args,**kw):
        nonlocal ppr_depth
        ppr_depth+=1
        try:result=pc(self,*args,**kw)
        finally:ppr_depth-=1
        if stack and self is core.life.hippo.episodic.vsa_dht:
            concepts=kw.get("seed_concepts")
            stack[-1]["calls"].append(dict(kind="ppr",concepts=concepts,seed_episode_ids=kw.get("seed_episode_ids"),shared_retrieval=kw.get("_query_retrieval") is not None,
                ranked_ids=result["ranked_episode_ids"],ranked_scores=result["ranked_scores"],status=result["status"],
                actual_concept_members={str(c):list(self.concept_to_episodes.get(c,())) for c in concepts or []}))
        return result
    DualHippocampus.verify=verify;SBCVSAShardedHippocampus.retrieve_multiprobe=dht;SBCVSAShardedHippocampus.ppr_associative_recall=ppr
    try:yield rows
    finally:
        DualHippocampus.verify=vc;SBCVSAShardedHippocampus.retrieve_multiprobe=dc;SBCVSAShardedHippocampus.ppr_associative_recall=pc

@torch.no_grad()
def run(path,seed):
    from tokenizers import Tokenizer
    oracle=Tokenizer.from_file(str(path/"tokenizer.json"))
    with tempfile.TemporaryDirectory(prefix="lane-public-recall-audit-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            core.episodic_token_evidence_enabled=True
            before=core.export_runtime_state();anchor=data_sha256(before)
            train=[]
            for obj,val in FACTS:
                p=prompt(obj,val);q=core.encode_text(p);v=core.encode_text(val)
                if q!=oracle.encode(" "+p,add_special_tokens=False).ids or len(v)!=1:raise RuntimeError("BPE oracle mismatch")
                train.append(TokenizedDialogPair("native-hippo-audit-authored",q,v))
            start=core.chemistry.tick
            with observe_recall(core) as training_trace:
                result=core.train_wave_with_neuromodulator_reward(train,wave_idx=1,training_modules=["hippocampus"])
            h=core.life.hippo.episodic
            training=dict(native_pairs=result.get("pairs"),actual_train_ticks=core.chemistry.tick-start,ca3_n_stored=h.n_stored,dht_resident=len(h.vsa_dht.episodes_vsa),training_trace=training_trace)
            stored=[]
            for e in h.episodes:
                if len(e)>5 and isinstance(e[5],dict):
                    pl=e[5];ep=pl["dht_episode_id"];addr=h.vsa_dht.episode_slot_codes[ep]
                    stored.append(dict(episode=ep,target_ids=pl["target_ids"],key=pl["key"],canonical_address=addr,address_sha256=data_sha256(addr),stored_ec_sha256=data_sha256(e[0]),stored_ca3_sha256=data_sha256(e[2])))
            if len(stored)!=len(FACTS) or len({x["episode"] for x in stored})!=len(FACTS):raise RuntimeError("native stored address identity missing")
            state=core.export_runtime_state();digest=data_sha256(state);rows=[]
            for arm,cycle in (("stock",None),("token3",3.)):
                core.load_runtime_state(state,remove_missing_attributes=True)
                if data_sha256(core.export_runtime_state())!=digest:raise RuntimeError("unmatched trained owner")
                if cycle is not None:core.life.hippo.theta.configure("token",cycle)
                for j,(obj,val) in enumerate(FACTS):
                    target=core.encode_text(val)[0];ep=next(x["episode"] for x in stored if x["target_ids"][0]==target)
                    for kind,p,expected,target_ep in (("exact",prompt(obj,val),target,ep),("paraphrase",para(obj,val),target,ep),("contradiction",prompt(obj,FACTS[(j+1)%len(FACTS)][1]),None,None)):
                        if core.encode_text(p)!=oracle.encode(" "+p,add_special_tokens=False).ids:raise RuntimeError("BPE oracle mismatch")
                        before_query=data_sha256(core.export_runtime_state())
                        with observe_recall(core) as trace:r=native_query(core,p,expected)
                        if before_query!=data_sha256(core.export_runtime_state()):raise RuntimeError("audit altered physical owner")
                        r.update(arm=arm,kind=kind,index=j,target_episode=target_ep,verify_trace=trace);rows.append(r)
            core.load_runtime_state(before,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("final rollback mismatch")
            return dict(seed=seed,training=training,stored=stored,rows=rows,release_permitted=False)
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[1567,1571]);a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);runs=[]
    for seed in a.seeds:
        r=run(a.assets,seed);runs.append(r);(d/"raw.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n")
        print(seed,len(r["rows"]),flush=True)
    metrics={}
    for arm in ("stock","token3"):
        for kind in ("exact","paraphrase","contradiction"):
            v=[x for r in runs for x in r["rows"] if (x["arm"],x["kind"])==(arm,kind)]
            t=[(q,z) for q in v for z in q["verify_trace"]];eligible=[(q,z) for q,z in t if z["gate"]["allowed"]]
            direct=[(q,c) for q,z in eligible for c in z["calls"] if c["kind"]=="direct_dht"]
            ppr=[(q,c) for q,z in eligible for c in z["calls"] if c["kind"]=="ppr"]
            ppr_only=sum(not z["recall_ids"] and any(c["kind"]=="ppr" and c["ranked_ids"] for c in z["calls"]) and z["spent_after"] for _,z in eligible)
            metrics[f"{arm}:{kind}"]=dict(queries=len(v),physical_ticks=sum(q["clock_ticks"] for q in v),verify_calls=len(t),eligible_calls=len(eligible),ppr_only_spent=ppr_only,direct_calls=len(direct),direct_nonempty=sum(bool(c["native_ids"]) for q,c in direct),ppr_nonempty=sum(bool(c["ranked_ids"]) for q,c in ppr),actual_vote_positive=sum(q["any_positive"] for q in v),
                native_target_top1=sum(bool(c["native_ids"]) and c["native_ids"][0]==q["target_episode"] for q,c in direct),exact_target_top1=sum(bool(c.get("exact_ids")) and c["exact_ids"][0]==q["target_episode"] for q,c in direct),soft_target_top1=sum(bool(c.get("soft_ids")) and c["soft_ids"][0]==q["target_episode"] for q,c in direct),ppr_target_top1=sum(bool(c["ranked_ids"]) and c["ranked_ids"][0]==q["target_episode"] for q,c in ppr))
    (d/"summary.json").write_text(json.dumps(dict(metrics=metrics,stored=sum(len(r["stored"]) for r in runs),training_ticks=sum(r["training"]["actual_train_ticks"] for r in runs)),indent=2,allow_nan=False)+"\n");print(metrics)
if __name__=="__main__":main()
