#!/usr/bin/env python3
"""V102 actual native vocab-bound sparse mapping vs portable dictionary."""
from __future__ import annotations
import argparse,json,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct,verify_codec
from tools.probes.deep_research_v_public_subspace_projector import inventory
from tools.probes.deep_research_v_subspace_archive import acquire
from ziwago.research.native_continual import projector_statistics,score_closed_loop
from ziwago.research.projector_column_archive import encode as portable
from ziwago.research.projector_sparse_index_archive import encode,decode
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(path,seed,n):
    with tempfile.TemporaryDirectory(prefix="lane-sparse-index-") as work:
        core=construct(path,seed,Path(work),False)
        try:
            loop=core.spiking_language_loop;old=set(loop.token_ids);loop.ensure_tokens([i for i in range(50257) if i not in old][:n-len(old)])
            if len(loop.token_ids)!=n:raise RuntimeError("actual registered vocabulary mismatch")
            cases,_=inventory(core,seed);codec=verify_codec(core,path,cases);initial=core.export_runtime_state();base=data_sha256(initial)
            caps,rows=acquire(core,cases["old"][0]);fit=projector_statistics(loop,caps)
            holder=SimpleNamespace(token_ids=list(loop.token_ids),w_projector=loop.w_projector.detach().clone())
            fit.commit(holder,block_size=1024,require_full_support=False);w=holder.w_projector;del fit,holder
            stats={};restored=None
            for arm,x in ((("untrained",loop.w_projector),("trained",w)) if n<=16384 else (("trained",w),)):
                raw,h,s=encode(loop,x);v=decode(loop,raw,expected_sha256=h,expected_weight_sha256=data_sha256(x))
                p,ph,ps=portable(loop,x)
                if data_sha256(v)!=data_sha256(x):raise RuntimeError("native exact archive mismatch")
                s.update(portable_archive_bytes=len(p),archive_sha256=h,weight_sha256=data_sha256(x),bit_exact=True)
                stats[arm]=s
                if arm=="trained":restored=v
            reports={}
            for arm,x in ("native",w),("sparse_archive",restored):
                core.load_runtime_state(initial,remove_missing_attributes=True);loop=core.spiking_language_loop;loop.w_projector.copy_(x)
                reports[arm]=score_closed_loop(core,cases["old"][1],max_tokens=4)
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=base:raise RuntimeError("owner rollback mismatch")
            return dict(seed=seed,vocab=n,codec=codec,receipts=rows,stats=stats,reports=reports,release_permitted=False)
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--seed",type=int,default=1451);p.add_argument("--sizes",type=int,nargs="+",default=[4096,50257]);a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);runs=[]
    for n in a.sizes:
        r=run(a.assets,a.seed,n);runs.append(r);(d/"raw.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n");print(n,r["stats"],flush=True)
    s=dict(runs=[dict(vocab=r["vocab"],stats=r["stats"],teacher_ticks=sum(x["actual_ticks"] for x in r["receipts"]),free_parity=sum(x==y for x,y in zip(r["reports"]["native"]["rows"],r["reports"]["sparse_archive"]["rows"],strict=True)),metrics={a:{k:g[k] for k in ("cases","exact","first_correct","physical_ticks")} for a,g in r["reports"].items()}) for r in runs])
    (d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
