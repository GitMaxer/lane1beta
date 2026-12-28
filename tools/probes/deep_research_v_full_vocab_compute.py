#!/usr/bin/env python3
"""V105 detached full native vocabulary dictionary compute on actual free features."""
from __future__ import annotations
import argparse,json,sys,tempfile,time,statistics
from types import SimpleNamespace
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct,verify_codec
from tools.probes.deep_research_v_public_subspace_projector import inventory
from tools.probes.deep_research_v_subspace_archive import acquire
from ziwago.research.native_continual import projector_statistics,score_closed_loop
from ziwago.research.on_policy_rehearsal import observe_features
from ziwago.research.projector_column_compute import compile_columns
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(path,seed,vocab):
    with tempfile.TemporaryDirectory(prefix="lane-column-compute-") as work:
        core=construct(path,seed,Path(work),False)
        try:
            loop=core.spiking_language_loop;old_ids=set(loop.token_ids);loop.ensure_tokens([i for i in range(50257) if i not in old_ids][:vocab-len(old_ids)])
            if len(loop.token_ids)!=vocab:raise RuntimeError("registered vocabulary mismatch")
            cases,_=inventory(core,seed);codec=verify_codec(core,path,cases)
            initial=core.export_runtime_state();anchor=data_sha256(initial);old,r1=acquire(core,cases["old"][0]);new,r2=acquire(core,cases["new"][0])
            fit=projector_statistics(loop,old+new);holder=SimpleNamespace(token_ids=list(loop.token_ids),w_projector=loop.w_projector.detach().clone());fit.commit(holder,block_size=1024,require_full_support=False);w=holder.w_projector;del fit,holder
            loop.w_projector.copy_(w);c=compile_columns(w,expected_sha256=data_sha256(w));rows=[];vectors=[];free_ticks=free_cases=eventless=0
            for kind in ("old","new"):
                for case in cases[kind][1]:
                    with observe_features(core) as seen:g=score_closed_loop(core,(case,),max_tokens=4)
                    free_ticks+=g["physical_ticks"];free_cases+=g["cases"]
                    if len(seen)!=len(g["rows"][0]["raw_decisions"]):raise RuntimeError("actual decision receipt mismatch")
                    for r in seen:
                        if not r["eventful"]:eventless+=1;continue
                        x=r["feature"].to(w)[None,:];full=x@w;comp=c.score(x)
                        rows.append(dict(case=case.case_id,position=r["position"],prefix=list(r["prefix"]),feature_sha256=data_sha256(x),score_bit_equal=torch.equal(full,comp),max_abs=float((full-comp).abs().max()),argmax_equal=int(full.argmax())==int(comp.argmax())))
                        vectors.append(x)
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("final owner rollback")
            if not vectors:raise RuntimeError("no eventful actual free features")
            # Timed detached products on same frozen actual features, not organism latency.
            batch=torch.cat(vectors);fns={"dense":lambda:batch@w,"dictionary":lambda:c.score(batch)}
            for fn in fns.values():
                for _ in range(5):fn()
            timing={k:[] for k in fns}
            for repeat in range(7):
                for k in (("dense","dictionary") if repeat%2==0 else ("dictionary","dense")):
                    fn=fns[k];start=time.perf_counter_ns()
                    for _ in range(15):fn()
                    timing[k].append((time.perf_counter_ns()-start)/15/1000.)
            return dict(seed=seed,codec=codec,receipts=r1+r2,stats=c.report(),actual_free_features=rows,actual_free_ticks=free_ticks,actual_free_cases=free_cases,eventless=eventless,timing_detached_batch_us=timing,batch_size=len(batch),dense_batch_score_max_abs=float(((batch@w)-c.score(batch)).abs().max()),release_permitted=False)
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--seed",type=int,default=1447);p.add_argument("--vocab",type=int,default=50257);a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);r=run(a.assets,a.seed,a.vocab)
    (d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    x=r["actual_free_features"];s=dict(teacher_ticks=sum(v["actual_ticks"] for v in r["receipts"]),stats=r["stats"],actual_free_features=len(x),actual_free_ticks=r["actual_free_ticks"],actual_free_cases=r["actual_free_cases"],eventless=r["eventless"],bit_equal=sum(v["score_bit_equal"] for v in x),argmax_equal=sum(v["argmax_equal"] for v in x),max_abs=max(v["max_abs"] for v in x),batch_size=r["batch_size"],dense_batch_score_max_abs=r["dense_batch_score_max_abs"],detached_median_batch_us={k:statistics.median(v) for k,v in r["timing_detached_batch_us"].items()})
    (d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
