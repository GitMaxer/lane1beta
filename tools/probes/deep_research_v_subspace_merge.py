#!/usr/bin/env python3
"""V81 same-owner actual BPE receipt shards, authenticated merge and revision."""
from __future__ import annotations
import argparse,json,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct,verify_codec
from tools.probes.deep_research_v_public_subspace_projector import inventory
from tools.probes.deep_research_v_subspace_archive import acquire
from ziwago.research.native_continual import compute_projector_proposal,score_closed_loop
from ziwago.research.subspace_revision import SubspaceRevision
from ziwago.research.subspace_archive import encode,decode
from ziwago.research.subspace_merge import merge
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(path,seed):
    with tempfile.TemporaryDirectory(prefix="lane-merge-") as work:
        core=construct(path,seed,Path(work),False)
        try:
            loop=core.spiking_language_loop;cases,_=inventory(core,seed);codec=verify_codec(core,path,cases)
            initial=core.export_runtime_state();anchor=data_sha256(initial)
            old,rows1=acquire(core,cases["old"][0]);new,rows2=acquire(core,cases["new"][0])
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("shared owner anchor mismatch")
            left=SubspaceRevision(loop);left.advance(loop,old,expected_sha256=left.sha256());right=SubspaceRevision(loop);right.advance(loop,new,expected_sha256=right.sha256())
            a,ah=encode(left);b,bh=encode(right);l=decode(loop,a,expected_sha256=ah);r=decode(loop,b,expected_sha256=bh)
            lr,lr_report=merge(loop,l,r,left_sha256=l.sha256(),right_sha256=r.sha256())
            rl,rl_report=merge(loop,r,l,left_sha256=r.sha256(),right_sha256=l.sha256())
            sys_ridge=compute_projector_proposal(loop,old+new)["candidate"]
            w_lr=lr.basis.solve().to(sys_ridge);w_rl=rl.basis.solve().to(sys_ridge)
            if not torch.equal(w_lr,sys_ridge) or not torch.equal(w_rl,sys_ridge):raise RuntimeError("native merged ridge parity failed")
            before=dict(lr=lr.basis.report(),rl=rl.basis.report())
            removed=old[:4];active=old[4:]+new
            rev_lr,comp_lr=lr.advance(loop,[],retract=removed,expected_sha256=lr.sha256(),compact=True)
            rev_rl,comp_rl=rl.advance(loop,[],retract=removed,expected_sha256=rl.sha256(),compact=True)
            ref=compute_projector_proposal(loop,active)["candidate"]
            if not torch.equal(rev_lr,ref) or not torch.equal(rev_rl,ref):raise RuntimeError("merged revision parity failed")
            reports={}
            for arm,w in ("clean",ref),("merge_lr",rev_lr),("merge_rl",rev_rl):
                core.load_runtime_state(initial,remove_missing_attributes=True);loop=core.spiking_language_loop;loop.w_projector.copy_(w)
                reports[arm]={k:score_closed_loop(core,cases[k][1],max_tokens=4) for k in ("old","new")}
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("owner rollback mismatch")
            return dict(seed=seed,codec=codec,receipt_rows=rows1+rows2,shard_bytes=[len(a),len(b)],shards=[left.basis.report(),right.basis.report()],merges=[lr_report,rl_report],union_stats=before,revision_stats=[lr.basis.report(),rl.basis.report()],compressions=[comp_lr,comp_rl],reports=reports,release_permitted=False)
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--seed",type=int,default=1451);a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);r=run(a.assets,a.seed)
    (d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    summary={k:r[k] for k in ("seed","shard_bytes","shards","merges","union_stats","revision_stats","compressions")};summary["actual_teacher_ticks"]=sum(x["actual_ticks"] for x in r["receipt_rows"]);summary["metrics"]={a:{d:{k:g[k] for k in ("cases","exact","first_correct","physical_ticks")} for d,g in rr.items()} for a,rr in r["reports"].items()}
    (d/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n");print(summary)
if __name__=="__main__":main()
