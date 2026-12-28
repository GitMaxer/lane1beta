#!/usr/bin/env python3
"""V104 detached exact-main full public BPE vocabulary dictionary requalification."""
from __future__ import annotations
import argparse,json,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research.public_bpe_helpers import check_assets,construct,verify_codec
from tools.probes.deep_research.subspace_main_panel_v68 import inventory,capture_actual
from tools.probes.deep_research.native_continual import projector_statistics,score_closed_loop
from tools.probes.deep_research.projector_column_archive import encode as portable
from tools.probes.deep_research.projector_sparse_index_archive import encode,decode
from tools.probes.deep_research.projector_column_compute import compile_columns
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(path,seed,arm,n):
    with tempfile.TemporaryDirectory(prefix="lane-main-full-dictionary-") as work:
        core=construct(path,seed,Path(work),False)
        try:
            loop=core.spiking_language_loop;old=set(loop.token_ids);loop.ensure_tokens([i for i in range(50257) if i not in old][:n-len(old)])
            if len(loop.token_ids)!=n:raise RuntimeError("actual native full vocabulary mismatch")
            train,test=inventory(core,seed);codec=verify_codec(core,path,{"old":(train,test)})
            initial=core.export_runtime_state();anchor=data_sha256(initial);caps=[];rows=[]
            for c in train:
                cap,ticks=capture_actual(core,c);caps.append(cap);rows.append(dict(case=c.case_id,feature_sha256=data_sha256(cap.features),receipt_sha256=data_sha256(vars(cap)),actual_ticks=ticks))
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("actual native owner rollback")
            p=projector_statistics(loop,caps);holder=SimpleNamespace(token_ids=list(loop.token_ids),w_projector=loop.w_projector.detach().clone())
            p.commit(holder,block_size=1024,require_full_support=False);w=holder.w_projector;del p,holder
            stats={}
            if arm=="dictionary":
                raw,h,s=encode(loop,w);v=decode(loop,raw,expected_sha256=h,expected_weight_sha256=data_sha256(w));pr,_,ps=portable(loop,w)
                d=compile_columns(w,expected_sha256=data_sha256(w));x=torch.cat([c.features for c in caps]).to(w)
                diffs=[(a[None,:]@w,d.score(a[None,:])) for a in x]
                stats=s|dict(portable_archive_bytes=len(pr),weight_hash_equal=data_sha256(v)==data_sha256(w),single_row_scores_equal=sum(torch.equal(a,b) for a,b in diffs),single_row_scores_n=len(diffs),score_max_abs=max(float((a-b).abs().max()) for a,b in diffs))
                weight=v
            else:weight=w
            loop.w_projector.copy_(weight);report=score_closed_loop(core,test,max_tokens=4)
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("final owner rollback")
            return dict(arm=arm,seed=seed,vocab=n,receipts=rows,codec_exact=len(codec),stats=stats,w_sha256=data_sha256(weight),report=report,release_permitted=False)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--vocab",type=int,default=50257);a=q.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);runs=[run(a.assets,1553,k,a.vocab) for k in ("native","dictionary")]
    (d/"raw.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n")
    x,y=runs;s=dict(vocab=a.vocab,teacher_ticks=sum(r["actual_ticks"] for s in runs for r in s["receipts"]),teacher_pairs_equal=sum(a["feature_sha256"]==b["feature_sha256"] for a,b in zip(x["receipts"],y["receipts"],strict=True)),weight_hash_equal=x["w_sha256"]==y["w_sha256"],free_rows_equal=sum(a==b for a,b in zip(x["report"]["rows"],y["report"]["rows"],strict=True)),stats=y["stats"],metrics={r["arm"]:{k:r["report"][k] for k in ("cases","exact","first_correct","physical_ticks")} for r in runs})
    (d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
