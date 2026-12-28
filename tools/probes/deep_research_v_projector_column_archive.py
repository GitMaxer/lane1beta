#!/usr/bin/env python3
"""V89 actual native full vocabulary lossless column archives."""
from __future__ import annotations
import argparse,json,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct,verify_codec
from tools.probes.deep_research_v_public_subspace_projector import inventory
from tools.probes.deep_research_v_subspace_archive import acquire
from ziwago.research.native_continual import compute_projector_proposal,score_closed_loop
from ziwago.research.projector_column_archive import encode,decode
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(path,seed):
    with tempfile.TemporaryDirectory(prefix="lane-column-dict-") as work:
        core=construct(path,seed,Path(work),False)
        try:
            loop=core.spiking_language_loop;cases,_=inventory(core,seed);codec=verify_codec(core,path,cases)
            initial=core.export_runtime_state();anchor=data_sha256(initial);old,r1=acquire(core,cases["old"][0]);new,r2=acquire(core,cases["new"][0])
            weights={"untrained":loop.w_projector.clone(),"old":compute_projector_proposal(loop,old)["candidate"],"union":compute_projector_proposal(loop,old+new)["candidate"],"revised":compute_projector_proposal(loop,old[4:]+new)["candidate"]}
            stats={};restored={}
            for arm,w in weights.items():
                raw,h,s=encode(loop,w);v=decode(loop,raw,expected_sha256=h,expected_weight_sha256=data_sha256(w))
                if data_sha256(v)!=data_sha256(w):raise RuntimeError("native exact column archive mismatch")
                s.update(archive_sha256=h,weight_sha256=data_sha256(w),bit_exact=True)
                stats[arm]=s;restored[arm]=v
            reports={}
            for arm,w in ("dense",weights["revised"]),("dictionary",restored["revised"]):
                core.load_runtime_state(initial,remove_missing_attributes=True);loop=core.spiking_language_loop;loop.w_projector.copy_(w)
                reports[arm]={k:score_closed_loop(core,cases[k][1],max_tokens=4) for k in ("old","new")}
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("owner rollback mismatch")
            return dict(seed=seed,codec=codec,receipts=r1+r2,stats=stats,reports=reports,release_permitted=False)
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--seed",type=int,default=1451);a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);r=run(a.assets,a.seed)
    (d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    s=dict(seed=a.seed,stats=r["stats"],teacher_ticks=sum(x["actual_ticks"] for x in r["receipts"]),free_parity=sum(a==b for k in ("old","new") for a,b in zip(r["reports"]["dense"][k]["rows"],r["reports"]["dictionary"][k]["rows"],strict=True)),metrics={a:{k:{v:g[v] for v in ("cases","exact","first_correct","physical_ticks")} for k,g in rr.items()} for a,rr in r["reports"].items()})
    (d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
