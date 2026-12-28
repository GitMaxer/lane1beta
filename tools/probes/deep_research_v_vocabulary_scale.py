#!/usr/bin/env python3
"""V95 actual native append-only output vocabulary scale qualification."""
from __future__ import annotations
import argparse,json,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct,verify_codec
from tools.probes.deep_research_v_public_subspace_projector import inventory
from tools.probes.deep_research_v_subspace_archive import acquire
from ziwago.research.native_continual import projector_statistics,compute_projector_proposal,score_closed_loop
from ziwago.research.projector_column_archive import encode,decode
from ziwago.cognition.language.local_projector import LocalProjector
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def small(path,seed):
    with tempfile.TemporaryDirectory(prefix="lane-small-vocab-") as work:
        core=construct(path,seed,Path(work),False)
        try:
            loop=core.spiking_language_loop;cases,_=inventory(core,seed);base=data_sha256(core.export_runtime_state())
            caps,rows=acquire(core,cases["old"][0]);state=projector_statistics(loop,caps).state_dict()
            if data_sha256(core.export_runtime_state())!=base:raise RuntimeError("small native owner rollback")
            return state,rows
        finally:core.close()
@torch.no_grad()
def expanded(path,seed,n,state,old_rows):
    with tempfile.TemporaryDirectory(prefix="lane-expanded-vocab-") as work:
        core=construct(path,seed,Path(work),False)
        try:
            loop=core.spiking_language_loop;existing=list(loop.token_ids);existing_set=set(existing);new=[i for i in range(50257) if i not in existing_set][:n-len(existing)]
            loop.ensure_tokens(new)
            if len(loop.token_ids)!=n or loop.token_ids[:len(existing)]!=existing:raise RuntimeError("native append-only vocabulary refused")
            cases,_=inventory(core,seed);codec=verify_codec(core,path,cases);initial=core.export_runtime_state();base=data_sha256(initial)
            caps,rows=acquire(core,cases["old"][0]);matching=sum(a["feature_sha256"]==b["feature_sha256"] for a,b in zip(rows,old_rows,strict=True))
            if n>4096:
                native=projector_statistics(loop,caps)
                clean_owner=SimpleNamespace(token_ids=list(loop.token_ids),w_projector=loop.w_projector.detach().clone())
                native.commit(clean_owner,block_size=1024,require_full_support=False);clean=clean_owner.w_projector
                del native,clean_owner
            else:clean=compute_projector_proposal(loop,caps)["candidate"]
            result=dict(seed=seed,vocab=n,codec=codec,actual_receipts=rows,feature_matches=matching,expected_matches=len(rows),release_permitted=False)
            if matching!=len(rows):
                result["status"]="independent_expanded_features_differ";return result
            # Existing explicit append-only statistics API, not relabelled old
            # TrainingCapture objects; independent actual expanded readout reference.
            fit=LocalProjector.resume(loop,state,pending=True);d=SimpleNamespace(token_ids=list(loop.token_ids),w_projector=loop.w_projector.clone())
            fit.commit(d,block_size=1024 if n>4096 else None,require_full_support=False);w=d.w_projector;del fit,d
            raw,h,s=encode(loop,w);v=decode(loop,raw,expected_sha256=h,expected_weight_sha256=data_sha256(w))
            result.update(status="completed",weight_bit_exact=torch.equal(w,clean),weight_max_abs=float((w-clean).abs().max()),archive=s,reports={})
            for arm,weight in ("independent_dense",clean),("resumed_dictionary",v):
                core.load_runtime_state(initial,remove_missing_attributes=True);loop=core.spiking_language_loop;loop.w_projector.copy_(weight)
                result["reports"][arm]=score_closed_loop(core,cases["old"][1],max_tokens=4)
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=base:raise RuntimeError("expanded owner rollback")
            return result
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--seed",type=int,default=1451);p.add_argument("--sizes",type=int,nargs="+",choices=(1024,4096,16384,50257),default=[1024,4096]);a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);state,rows=small(a.assets,a.seed)
    result=[]
    for n in a.sizes:
        r=expanded(a.assets,a.seed,n,state,rows);result.append(r)
        (d/"raw.json").write_text(json.dumps(dict(small_receipts=rows,runs=result),indent=2,allow_nan=False)+"\n")
        print(n,r["status"],r.get("archive"),flush=True)
    s=dict(small_teacher_ticks=sum(x["actual_ticks"] for x in rows),runs=[{k:v for k,v in r.items() if k not in ("codec","actual_receipts","reports")}|dict(teacher_ticks=sum(x["actual_ticks"] for x in r["actual_receipts"]),metrics={a:{k:g[k] for k in ("cases","exact","first_correct","physical_ticks")} for a,g in r.get("reports",{}).items()}) for r in result])
    (d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
